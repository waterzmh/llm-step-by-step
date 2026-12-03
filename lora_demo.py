import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from artifacts import DEFAULT_MODEL_PATH, load_model_package
from data import encode, encode_completion, load_completion_samples, pad_completion_batch
from generation import generate_completion
from lora import attach_q_lora, load_q_adapter, save_q_adapter


CORPUS = Path(__file__).resolve().parent / "corpus"


def completion_loss(logits, labels):
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )


def evaluate(model, samples, token_to_id):
    model.eval()
    return sum(
        generate_completion(model, prompt, token_to_id) == encode(answer, token_to_id)[1:]
        for prompt, answer in samples
    )


def main():
    parser = argparse.ArgumentParser(description="第 10 章 LoRA 冻结、保存和加载")
    parser.add_argument("--base-model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps 必须大于 0")

    torch.manual_seed(42)
    model, package = load_model_package(args.base_model)
    token_to_id = {token: index for index, token in enumerate(package["vocabulary"])}
    samples = load_completion_samples(CORPUS / "train.jsonl")
    validation = load_completion_samples(CORPUS / "valid.jsonl")
    encoded = [encode_completion(prompt, answer, token_to_id) for prompt, answer in samples]
    inputs, mask, labels = pad_completion_batch(encoded, token_to_id["<pad>"])

    base_matches = evaluate(model, validation, token_to_id)
    with torch.no_grad():
        base_logits = model(inputs, attention_mask=mask)
        base_loss = completion_loss(base_logits, labels).item()
    adapter = attach_q_lora(model)
    with torch.no_grad():
        initial_logits = model(inputs, attention_mask=mask)
    torch.testing.assert_close(initial_logits, base_logits, rtol=0, atol=0)

    params = {name: param for name, param in model.named_parameters() if param.requires_grad}
    frozen = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not param.requires_grad
    }
    for name, param in params.items():
        print(f"可训练参数 {name} {tuple(param.shape)}")
    print(f"可训练元素数 {sum(param.numel() for param in params.values())}")
    optimizer = torch.optim.SGD(params.values(), lr=0.1)

    args.run_dir.mkdir(parents=True, exist_ok=False)
    model.train()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = completion_loss(model(inputs, attention_mask=mask), labels)
        loss.backward()
        if step <= 2:
            a_grad = adapter.lora_a.weight.grad.norm().item()
            b_grad = adapter.lora_b.weight.grad.norm().item()
            print(f"第 {step} 步 | A 梯度范数 {a_grad:.6f} | B 梯度范数 {b_grad:.6f}")
        optimizer.step()

    for name, param in model.named_parameters():
        if name in frozen:
            torch.testing.assert_close(param, frozen[name], rtol=0, atol=0)
            if param.grad is not None:
                raise RuntimeError(f"冻结权重出现梯度：{name}")
    print("冻结权重验证通过")

    adapter_path = args.run_dir / "adapter.pt"
    save_q_adapter(adapter_path, model, args.base_model)
    restored, _ = load_model_package(args.base_model)
    load_q_adapter(adapter_path, restored, args.base_model)
    model.eval()
    restored.eval()
    with torch.no_grad():
        adapted_logits = model(inputs, attention_mask=mask)
        restored_logits = restored(inputs, attention_mask=mask)
        adapted_loss = completion_loss(adapted_logits, labels).item()
    torch.testing.assert_close(adapted_logits, restored_logits, rtol=0, atol=0)

    adapted_matches = evaluate(restored, validation, token_to_id)
    print(f"训练损失 {base_loss:.6f} → {adapted_loss:.6f}")
    print(f"固定验证集完整命中 {base_matches}/{len(validation)} → {adapted_matches}/{len(validation)}")
    print(f"已保存且回读核对通过 {adapter_path}")


if __name__ == "__main__":
    main()
