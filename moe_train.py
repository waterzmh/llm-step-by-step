"""第 13 章，把现有 SwiGLU 转成稀疏专家，并按监督 token 数累积梯度。"""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from artifacts import DEFAULT_MODEL_PATH, load_model_package, save_model_package
from data import encode_completion, load_completion_samples, pad_completion_batch
from moe import convert_ffn_to_moe


DEFAULT_TRAIN_FILE = Path(__file__).resolve().parent / "corpus" / "train.jsonl"


def accumulate_window(model, micro_batches, pad_id, *, use_aux_loss):
    # 用整次更新的监督 token 数作分母，各 micro-batch 计算完即反传。
    supervised_counts = [
        sum(target != -100 for _, labels in batch for target in labels[1:])
        for batch in micro_batches
    ]
    total_supervised = sum(supervised_counts)
    total_input = sum(len(ids) for batch in micro_batches for ids, _ in batch)
    if total_supervised == 0:
        raise ValueError("本次更新至少需要一个有效监督 token")

    loss_sum = 0.0
    routes = []
    routed_tokens = 0
    balance_loss = 0.0
    for batch in micro_batches:
        input_ids, attention_mask, labels = pad_completion_batch(batch, pad_id)
        logits = model(input_ids, attention_mask=attention_mask)
        # 位置 t 对应位置 t+1 的标签；sum 保留每个 token 的等权贡献。
        token_loss_sum = F.cross_entropy(
            logits[:, :-1].transpose(1, 2), labels[:, 1:], ignore_index=-100, reduction="sum"
        )
        objective = token_loss_sum / total_supervised
        metrics = model.moe.last_route_metrics
        routed_tokens += metrics["valid_tokens"]
        routes.append(metrics["assignment_counts"])
        if use_aux_loss:
            # 负载均衡使用各 micro-batch 的统计，按有效输入 token 加权。
            # 它是额外的目标，与一次性打包的全局负载统计可以不同。
            auxiliary = model.moe.aux_loss * (metrics["valid_tokens"] / total_input)
            objective = objective + auxiliary
            balance_loss += auxiliary.item()
        if not torch.isfinite(objective):
            raise RuntimeError("训练目标出现非有限值")
        objective.backward()
        loss_sum += token_loss_sum.item()

    if routed_tokens != total_input:
        raise RuntimeError("路由统计与有效输入 token 数不一致")
    return {
        "supervised_tokens_per_micro_batch": supervised_counts,
        "supervised_tokens": total_supervised,
        "input_tokens": total_input,
        "expert_assignments_per_micro_batch": routes,
        "cross_entropy": loss_sum / total_supervised,
        "balance_loss": balance_loss,
    }


def check_accumulation(model, micro_batches, pad_id):
    # 只比较主任务交叉熵的梯度。两份模型使用相同权重与训练样本。
    accumulated = deepcopy(model)
    combined = deepcopy(model)
    comparison_batch = [sample for batch in micro_batches for sample in batch]
    accumulated_metrics = accumulate_window(accumulated, micro_batches, pad_id, use_aux_loss=False)
    combined_metrics = accumulate_window(combined, [comparison_batch], pad_id, use_aux_loss=False)
    max_difference = 0.0
    for (name, first), second in zip(accumulated.named_parameters(), combined.parameters(), strict=True):
        if first.grad is None and second.grad is None:
            continue
        first_grad = first.grad if first.grad is not None else torch.zeros_like(first)
        second_grad = second.grad if second.grad is not None else torch.zeros_like(second)
        torch.testing.assert_close(first_grad, second_grad, atol=1e-6, rtol=1e-5, msg=lambda msg: f"{name}: {msg}")
        max_difference = max(max_difference, (first_grad - second_grad).abs().max().item())
    if not math.isclose(
        accumulated_metrics["cross_entropy"], combined_metrics["cross_entropy"], abs_tol=1e-6
    ):
        raise RuntimeError("两种组 batch 方式的 token 平均交叉熵不一致")
    return {
        "supervised_tokens_per_micro_batch": accumulated_metrics["supervised_tokens_per_micro_batch"],
        "max_gradient_difference": max_difference,
    }


def train(args):
    torch.manual_seed(42)
    model, dense_package = load_model_package(args.model_path)
    if dense_package["model_config"].get("moe_num_experts") is not None:
        raise ValueError("请传入用于转换的普通 MiniLM 模型包")
    token_to_id = {token: index for index, token in enumerate(dense_package["vocabulary"])}
    samples = load_completion_samples(args.train_file)
    encoded = [encode_completion(prompt, answer, token_to_id) for prompt, answer in samples]
    pad_id = token_to_id["<pad>"]
    micro_batches = [
        encoded[start : start + args.micro_batch_size]
        for start in range(0, len(encoded), args.micro_batch_size)
    ]
    dense_parameters = sum(parameter.numel() for parameter in model.parameters())
    expert_parameters = sum(layer.weight.numel() for layer in (model.gate_proj, model.up_proj, model.down_proj))

    input_ids, attention_mask, _ = pad_completion_batch(micro_batches[0], pad_id)
    model.eval()
    with torch.no_grad():
        dense_logits = model(input_ids, attention_mask=attention_mask)
        moe = convert_ffn_to_moe(model, args.num_experts, args.top_k, args.aux_weight)
        moe_logits = model(input_ids, attention_mask=attention_mask)
        valid = attention_mask.bool()
        torch.testing.assert_close(moe_logits[valid], dense_logits[valid], atol=1e-6, rtol=1e-5)
        initial_difference = (moe_logits[valid] - dense_logits[valid]).abs().max().item()
    route_example = moe.last_route_metrics["first_token"]
    router_parameters = sum(parameter.numel() for parameter in moe.router.parameters())
    shared_parameters = dense_parameters - expert_parameters
    parameter_counts = {
        "dense_total": dense_parameters,
        "dense_ffn": expert_parameters,
        "shared": shared_parameters,
        "router": router_parameters,
        "all_experts": expert_parameters * args.num_experts,
        "experts_active_per_token": expert_parameters * args.top_k,
        "moe_total": sum(parameter.numel() for parameter in model.parameters()),
        "moe_active_per_token": shared_parameters + router_parameters + expert_parameters * args.top_k,
    }
    # 默认语料有三条。用前两条和剩下一条构成监督量 12 与 6 的对照。
    accumulation_check = None
    if len(encoded) >= 2:
        examples = encoded[:3]
        accumulation_check = check_accumulation(model, [examples[:-1], examples[-1:]], pad_id)
        print(f"累积梯度对照 {accumulation_check}")
    print(f"参数量 {parameter_counts}")

    args.run_dir.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate)
    model.train()
    updates = []
    for epoch in range(1, args.epochs + 1):
        for start in range(0, len(micro_batches), args.grad_accum_steps):
            window = micro_batches[start : start + args.grad_accum_steps]
            optimizer.zero_grad(set_to_none=True)
            metrics = accumulate_window(model, window, pad_id, use_aux_loss=args.aux_weight > 0)
            optimizer.step()
            updates.append({"epoch": epoch, **metrics})
            print(
                f"更新 {len(updates)} | micro-batch {metrics['supervised_tokens_per_micro_batch']} "
                f"| loss {metrics['cross_entropy']:.6f} | 专家调用 {metrics['expert_assignments_per_micro_batch']}"
            )

    config = dense_package["model_config"] | {
        "moe_num_experts": args.num_experts,
        "moe_top_k": args.top_k,
        "moe_aux_weight": args.aux_weight,
    }
    package = {**dense_package, "model_config": config}
    model_path = args.run_dir / "model.pt"
    save_model_package(model_path, model, package)
    reloaded, _ = load_model_package(model_path)
    model.eval()
    reloaded.eval()
    with torch.no_grad():
        reload_equal = torch.equal(
            model(input_ids, attention_mask=attention_mask),
            reloaded(input_ids, attention_mask=attention_mask),
        )
    if not reload_equal:
        raise RuntimeError("MoE 模型保存重载后的 logits 不一致")
    report = {
        "model_config": config,
        "parameter_counts": parameter_counts,
        "dense_to_moe_initial_max_logit_difference": initial_difference,
        "accumulation_check": accumulation_check,
        "first_token_route": route_example,
        "updates": updates,
        "reload_equal": reload_equal,
    }
    with (args.run_dir / "report.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(f"重载 logits 一致 | {model_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--run-dir", type=Path, required=True, help="必须是尚不存在的新目录")
    parser.add_argument("--num-experts", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--aux-weight", type=float, default=0.01)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    if args.num_experts < 2 or not 1 <= args.top_k <= args.num_experts:
        parser.error("num-experts 至少为 2，top-k 至少为 1 且不超过专家数")
    if min(args.micro_batch_size, args.grad_accum_steps, args.epochs) < 1:
        parser.error("micro-batch-size、grad-accum-steps、epochs 必须为正整数")
    if not math.isfinite(args.aux_weight) or args.aux_weight < 0:
        parser.error("aux-weight 必须为有限非负数")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate 必须为有限正数")
    train(args)


if __name__ == "__main__":
    main()
