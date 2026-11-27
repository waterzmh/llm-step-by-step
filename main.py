import torch
from torch.nn import functional as F

from model import MiniLM
from data import encode, encode_completion
from pathlib import Path
from generation import generate_completion
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--resume", type=Path)
parser.add_argument("--run-dir", type=Path)
parser.add_argument("--momentum", type=float, default=0.0)
args = parser.parse_args()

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

encoded = [encode_completion(prompt, answer, token_to_id) for prompt, answer in samples]
input_ids = torch.tensor([ids for ids, _ in encoded], dtype=torch.long)
attention_mask = torch.ones_like(input_ids)
labels = torch.tensor([targets for _, targets in encoded], dtype=torch.long)

print("右移对齐后的第一条目标：", labels[0, 1:])
print("有效目标数：", (labels[:, 1:] != -100).sum().item())

print("input_ids：", input_ids)
print("attention_mask：", attention_mask)
print("labels：", labels)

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
    model.load_state_dict(checkpoint["model_state_dict"])

optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=args.momentum)
start_step = 0

if checkpoint is not None:
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    torch.set_rng_state(checkpoint["rng_state"])
    start_step = checkpoint["step"]

if args.steps <= start_step:
    parser.error("--steps 必须大于断点里已完成的步数")
if args.run_dir is not None:
    args.run_dir.mkdir(parents=True, exist_ok=False)

for step in range(start_step + 1, args.steps + 1):
    optimizer.zero_grad(set_to_none=True)

    logits = model(input_ids, attention_mask=attention_mask)
    prediction_logits = logits[:, :-1, :]
    target_ids = labels[:, 1:]
    loss = F.cross_entropy(
        prediction_logits.reshape(-1, vocabulary_size),
        target_ids.reshape(-1),
        ignore_index=-100,
    )

    loss.backward()
    optimizer.step()

    if args.run_dir is not None and (step % 100 == 0 or step == args.steps):
        checkpoint_path = args.run_dir / f"step-{step:04d}.pt"
        pending_path = checkpoint_path.with_suffix(".tmp")
        torch.save(
            {
                "step": step,
                "model_config": model_config,
                "vocabulary": vocabulary,
                "samples": samples,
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
correct = 0

for prompt, answer in samples:
    generated_ids = generate_completion(model, prompt, token_to_id)
    expected_ids = encode(answer, token_to_id)[1:]  # 去掉 <bos>，保留 <eos>
    matched = generated_ids == expected_ids
    correct += int(matched)

    generated = " ".join(vocabulary[token_id] for token_id in generated_ids)
    print(f"{prompt} → {generated} | {'命中' if matched else '未命中'}")

print(f"训练样本完整命中：{correct}/{len(samples)}")        
