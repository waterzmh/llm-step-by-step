import torch
from torch.nn import functional as F

from model import MiniLM
from data import encode, encode_completion,load_completion_samples,pad_completion_batch
from pathlib import Path
from generation import generate_completion
import argparse
from time import perf_counter

parser = argparse.ArgumentParser()
budget = parser.add_mutually_exclusive_group()
budget.add_argument("--steps", type=int, default=200)
budget.add_argument("--epochs", type=int)
parser.add_argument("--resume", type=Path)
parser.add_argument("--momentum", type=float, default=0.0)
parser.add_argument("--batch-size", type=int, default=2)
parser.add_argument("--group-by-length", action="store_true")
parser.add_argument("--train-file", type=Path)
parser.add_argument("--valid-file", type=Path)
parser.add_argument("--run-dir", type=Path)
args = parser.parse_args()

if args.train_file is not None and args.run_dir is None:
    parser.error("训练新语料请指定新的 --run-dir")
if args.batch_size < 1:
    parser.error("--batch-size 必须大于 0")

if args.resume is not None and args.run_dir is None:
    parser.error("续训时请用 --run-dir 指定新的结果目录")

vocabulary = ["<bos>", "我", "爱", "学习", "。", "你", "模型", "<eos>", "<pad>"]
vocabulary.extend(["<user>", "<assistant>", "<think>", "</think>"])
vocabulary_size = len(vocabulary)

token_to_id = {}
for token_id, token in enumerate(vocabulary):
    token_to_id[token] = token_id

samples = [
    ("<user> 我 爱 <assistant>", "<think> 我 </think> 学习 。"),
    ("<user> 你 爱 <assistant>", "<think> 你 </think> 模型 。"),
]

if args.train_file is not None:
    samples = load_completion_samples(args.train_file)

valid_samples = load_completion_samples(args.valid_file) if args.valid_file else []

if {prompt for prompt, _ in samples} & {prompt for prompt, _ in valid_samples}:
    parser.error("训练集和验证集存在相同提示")

encoded = [encode_completion(prompt, answer, token_to_id) for prompt, answer in samples]
if args.group_by_length:
    sample_lengths = [len(ids) for ids, _ in encoded]
    order = sorted(range(len(encoded)), key=lambda index: sample_lengths[index])
    samples = [samples[index] for index in order]
    encoded = [encoded[index] for index in order]

print(f"训练样本：{len(samples)} | 验证样本：{len(valid_samples)}")


torch.manual_seed(42)
model_config = {
    "vocabulary_size": vocabulary_size,
    "hidden_size": 4,
    "num_heads": 2,
    "num_kv_heads": 1,
}
model = MiniLM(**model_config)

checkpoint = None

if args.resume is None:
    pretrain_dir = Path(__file__).resolve().parent / "runs" / "learning-06-pretrain"
    weights = torch.load(pretrain_dir / "weights.pt", map_location="cpu", weights_only=True)

    old_embedding = weights["embedding.weight"]
    role_rows = model.embedding.weight.detach()[old_embedding.shape[0]:]
    expanded_embedding = torch.cat((old_embedding, role_rows), dim=0)

    weights["embedding.weight"] = expanded_embedding
    weights["lm_head.weight"] = expanded_embedding
    model.load_state_dict(weights)
else:
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
    if (
        checkpoint["model_config"] != model_config
        or checkpoint["vocabulary"] != vocabulary
        or checkpoint["samples"] != samples
    ):
        raise ValueError("断点的模型配置、词表或训练样本与当前代码不一致")
    if checkpoint.get("batch_size", len(samples)) != args.batch_size:
        raise ValueError("断点的 batch_size 与当前参数不一致")
    model.load_state_dict(checkpoint["model_state_dict"])

optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=args.momentum)
start_step = 0

if checkpoint is not None:
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    torch.set_rng_state(checkpoint["rng_state"])
    start_step = checkpoint["step"]

sample_count = len(encoded)
batches_per_epoch = (sample_count + args.batch_size - 1) // args.batch_size

target_steps = args.steps
if args.epochs is not None:
    target_steps = args.epochs * batches_per_epoch

if target_steps <= start_step:
    parser.error("训练目标步数必须大于断点已完成的步数")
if args.run_dir is not None:
    args.run_dir.mkdir(parents=True, exist_ok=False)

updates_this_run = target_steps - start_step

input_tokens_done = 0
supervised_tokens_done = 0
pad_positions_done = 0
started_at = perf_counter()

for step in range(start_step + 1, target_steps + 1):
    batch_index = (step - 1) % batches_per_epoch
    left = batch_index * args.batch_size
    right = min(left + args.batch_size, sample_count)

    batch_input_ids, batch_mask, batch_labels = pad_completion_batch(
        encoded[left:right], token_to_id["<pad>"]
    )
    target_ids = batch_labels[:, 1:]

    optimizer.zero_grad(set_to_none=True)
    logits = model(batch_input_ids, attention_mask=batch_mask)
    prediction_logits = logits[:, :-1, :]
    loss = F.cross_entropy(
        prediction_logits.reshape(-1, vocabulary_size),
        target_ids.reshape(-1),
        ignore_index=-100,
    )
    loss.backward()
    optimizer.step()

    batch_tokens = batch_mask.sum().item()
    input_tokens_done += batch_tokens
    supervised_tokens_done += (target_ids != -100).sum().item()
    pad_count = batch_input_ids.numel() - batch_tokens
    pad_positions_done += pad_count

    if step <= start_step + 4:
        print(f"第 {step} 步 | 形状 {tuple(batch_input_ids.shape)} | PAD {pad_count}")

    if step <= start_step + 4:
        print(f"第 {step} 步 | 样本切片 [{left}:{right}] | {tuple(batch_input_ids.shape)}")

    if args.run_dir is not None and (step % 100 == 0 or step == target_steps):
        checkpoint_path = args.run_dir / f"step-{step:04d}.pt"
        pending_path = checkpoint_path.with_suffix(".tmp")
        torch.save(
            {
                "step": step,
                "model_config": model_config,
                "vocabulary": vocabulary,
                "samples": samples,
                "batch_size": args.batch_size,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "rng_state": torch.get_rng_state(),
            },
            pending_path,
        )
        pending_path.replace(checkpoint_path)
        print(f"训练断点已保存：{checkpoint_path}")

    if step == start_step + 1 or step % 100 == 0:
        print(f"第 {step} 步 | 更新前 loss：{loss.item():.6f}")

elapsed = perf_counter() - started_at


print(f"本次更新：{updates_this_run}")
print(f"本次 PAD 位置：{pad_positions_done} | 张量位置总数：{input_tokens_done + pad_positions_done}")
print(f"本次输入 token：{input_tokens_done} | 参与 loss：{supervised_tokens_done}")
print(f"训练段耗时：{elapsed:.3f} 秒 | 输入吞吐：{input_tokens_done / elapsed:.1f} token/s")

run_dir = args.run_dir or (Path(__file__).resolve().parent / "runs" / "learning-08-inference")

model_path = run_dir / "model.pt"
torch.save(
    {
        "model_config": model_config,
        "vocabulary": vocabulary,
        "model_state_dict": model.state_dict(),
    },
    model_path,
)
print(f"推理文件已保存：{model_path}")

model.eval()

def evaluate(name, examples):
    correct = 0

    for prompt, answer in examples:
        generated_ids = generate_completion(model, prompt, token_to_id)
        expected_ids = encode(answer, token_to_id)[1:]
        matched = generated_ids == expected_ids
        correct += int(matched)

        generated = " ".join(vocabulary[token_id] for token_id in generated_ids)
        print(f"{prompt} → {generated} | {'命中' if matched else '未命中'}")

    print(f"{name}完整命中：{correct}/{len(examples)}")

evaluate("训练样本", samples)
if valid_samples:
    evaluate("验证样本", valid_samples)
