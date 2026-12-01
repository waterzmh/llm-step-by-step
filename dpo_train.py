import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from artifacts import DEFAULT_MODEL_PATH, load_model_package, save_model_package
from data import encode_completion, pad_completion_batch
from scoring import completion_log_probs


def load_preferences(path):
    records = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"第 {line_number} 行必须是 JSON 对象")
            for key in ("prompt", "chosen", "rejected"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"第 {line_number} 行的 {key} 必须是非空字符串")
            if row["chosen"].split() == row["rejected"].split():
                raise ValueError(f"第 {line_number} 行的 chosen 与 rejected 必须不同")
            records.append(row)
    if not records:
        raise ValueError("偏好文件至少需要一对回答")
    return records


def dpo_loss(policy_chosen, policy_rejected, reference_chosen, reference_rejected, beta):
    policy_gap = policy_chosen - policy_rejected
    reference_gap = reference_chosen - reference_rejected
    relative_margin = policy_gap - reference_gap
    loss = -F.logsigmoid(beta * relative_margin).mean()
    return loss, relative_margin


def sequence_scores(model, batch):
    token_log_probs, response_mask = completion_log_probs(model, *batch)
    # DPO 使用整段回答的 log 概率之和，不按回答长度取平均。
    return token_log_probs.sum(dim=-1), response_mask


def measure(model, batch, reference_scores, pair_count, beta):
    with torch.no_grad():
        scores, response_mask = sequence_scores(model, batch)
        loss, margin = dpo_loss(
            scores[:pair_count], scores[pair_count:],
            reference_scores[:pair_count], reference_scores[pair_count:], beta,
        )
    return {
        "loss": loss.item(),
        "chosen_logp": scores[:pair_count].tolist(),
        "rejected_logp": scores[pair_count:].tolist(),
        "relative_margin": margin.tolist(),
        "mean_relative_margin": margin.mean().item(),
        "response_token_counts": response_mask.sum(dim=-1).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description="在已有模型上用成对回答执行 DPO")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--preferences-file", type=Path,
        default=Path(__file__).resolve().parent / "corpus" / "preferences.jsonl",
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps 必须大于 0")
    if not math.isfinite(args.beta) or args.beta <= 0:
        parser.error("--beta 必须是有限正数")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate 必须是有限正数")
    if args.run_dir.exists():
        parser.error("--run-dir 必须是尚不存在的新目录")

    torch.set_num_threads(1)
    policy, package = load_model_package(args.model_path)
    with args.model_path.open("rb") as file:
        model_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    policy.train()
    reference = deepcopy(policy)
    reference.eval()
    reference.requires_grad_(False)
    reference_before = {
        name: value.detach().clone() for name, value in reference.state_dict().items()
    }

    token_to_id = {token: index for index, token in enumerate(package["vocabulary"])}
    records = load_preferences(args.preferences_file)
    pair_count = len(records)
    # 前半批是 chosen，后半批是同序号的 rejected，二者共用同一条 prompt。
    encoded = []
    for answer_key in ("chosen", "rejected"):
        for row in records:
            encoded.append(encode_completion(row["prompt"], row[answer_key], token_to_id))
    batch = pad_completion_batch(encoded, token_to_id["<pad>"])
    with torch.no_grad():
        reference_scores, _ = sequence_scores(reference, batch)
    before = measure(policy, batch, reference_scores, pair_count, args.beta)

    args.run_dir.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.SGD(policy.parameters(), lr=args.learning_rate)
    history = []
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        scores, _ = sequence_scores(policy, batch)
        loss, margin = dpo_loss(
            scores[:pair_count], scores[pair_count:],
            reference_scores[:pair_count], reference_scores[pair_count:], args.beta,
        )
        if not torch.isfinite(loss):
            raise RuntimeError("DPO loss 出现非有限值，请检查学习率与数据")
        history.append({
            "step": step,
            "loss_before_update": loss.item(),
            "mean_margin_before_update": margin.detach().mean().item(),
        })
        loss.backward()
        optimizer.step()

    policy.eval()
    after = measure(policy, batch, reference_scores, pair_count, args.beta)
    reference_unchanged = all(
        torch.equal(value, reference_before[name])
        for name, value in reference.state_dict().items()
    )
    reference_has_no_grad = all(parameter.grad is None for parameter in reference.parameters())
    if not reference_unchanged or not reference_has_no_grad:
        raise RuntimeError("reference 应冻结且保持不变")
    with torch.no_grad():
        final_reference_scores, _ = sequence_scores(reference, batch)
    if not torch.equal(final_reference_scores, reference_scores):
        raise RuntimeError("reference 的回答分数不应变化")

    model_path = args.run_dir / "model.pt"
    save_model_package(model_path, policy, package)
    save_model_package(args.run_dir / "reference.pt", reference, package)
    reloaded, _ = load_model_package(model_path)
    reloaded.eval()
    with torch.no_grad():
        expected_logits = policy(batch[0], attention_mask=batch[1])
        reloaded_logits = reloaded(batch[0], attention_mask=batch[1])
    reload_equal = torch.equal(expected_logits, reloaded_logits)
    if not reload_equal:
        raise RuntimeError("DPO 模型保存、重载后的 logits 不一致")

    report = {
        "objective": "dpo",
        "model_path": str(args.model_path.resolve()),
        "model_sha256": model_sha256,
        "preferences_file": str(args.preferences_file.resolve()),
        "pair_count": pair_count,
        "steps": args.steps,
        "beta": args.beta,
        "learning_rate": args.learning_rate,
        "sequence_logp_reduction": "sum_response_tokens_including_eos",
        "reference_chosen_logp": reference_scores[:pair_count].tolist(),
        "reference_rejected_logp": reference_scores[pair_count:].tolist(),
        "before": before,
        "after": after,
        "history": history,
        "reference_unchanged": reference_unchanged,
        "reference_has_no_grad": reference_has_no_grad,
        "reload_logits_equal": reload_equal,
        "mean_margin_improved": after["mean_relative_margin"] > before["mean_relative_margin"],
    }
    report_path = args.run_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"偏好对：{pair_count} | 更新：{args.steps} | beta：{args.beta}")
    print(f"平均相对 margin：{before['mean_relative_margin']:.6f} → {after['mean_relative_margin']:.6f}")
    print(f"DPO loss：{before['loss']:.6f} → {after['loss']:.6f}")
    print(f"reference 未变：{reference_unchanged} | 重载一致：{reload_equal}")
    print(f"模型：{model_path}\n报告：{report_path}")


if __name__ == "__main__":
    main()
