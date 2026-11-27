import torch
from torch.nn import functional as F

from model import MiniLM
from data import encode, encode_completion
from pathlib import Path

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
model = MiniLM(vocabulary_size, hidden_size=4, num_heads=2, num_kv_heads=1)

pretrain_dir = Path(__file__).resolve().parent / "runs" / "learning-06-pretrain"
weights = torch.load(pretrain_dir / "weights.pt", map_location="cpu", weights_only=True)

old_embedding = weights["embedding.weight"]
role_rows = model.embedding.weight.detach()[old_embedding.shape[0]:]
expanded_embedding = torch.cat((old_embedding, role_rows), dim=0)

weights["embedding.weight"] = expanded_embedding
weights["lm_head.weight"] = expanded_embedding
model.load_state_dict(weights)

optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

for step in range(1, 201):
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

    if step == 1 or step % 100 == 0:
        print(f"第 {step} 步 | 更新前 loss：{loss.item():.6f}")

model.eval()
correct = 0


def generate_completion(prompt, max_new_tokens=6):
    sequence = encode(prompt, token_to_id)[:-1]  # 去掉提示末尾的 <eos>
    generated_ids = []

    with torch.no_grad():
        for _ in range(max_new_tokens):
            prefix = torch.tensor([sequence], dtype=torch.long)
            next_id = model(prefix)[0, -1].argmax().item()

            generated_ids.append(next_id)
            sequence.append(next_id)

            if next_id == token_to_id["<eos>"]:
                break

    return generated_ids

for prompt, answer in samples:
    generated_ids = generate_completion(prompt)
    expected_ids = encode(answer, token_to_id)[1:]  # 去掉 <bos>，保留 <eos>
    matched = generated_ids == expected_ids
    correct += int(matched)

    generated = " ".join(vocabulary[token_id] for token_id in generated_ids)
    print(f"{prompt} → {generated} | {'命中' if matched else '未命中'}")

print(f"训练样本完整命中：{correct}/{len(samples)}")        
