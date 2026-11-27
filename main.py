import torch
from torch.nn import functional as F

from model import MiniLM
from data import build_batch, encode
from pathlib import Path

vocabulary = ["<bos>", "我", "爱", "学习", "。", "你", "模型", "<eos>", "<pad>"]
vocabulary_size = len(vocabulary)

token_to_id = {}
for token_id, token in enumerate(vocabulary):
    token_to_id[token] = token_id

samples = [
    ("我 爱", "学习 。"),
    ("你 爱", "模型 。"),
]

texts = [prompt + " " + answer for prompt, answer in samples]
input_ids, attention_mask, labels = build_batch(texts, token_to_id)

print("右移对齐后的第一条目标：", labels[0, 1:])
print("有效目标数：", (labels[:, 1:] != -100).sum().item())

print("input_ids：", input_ids)
print("attention_mask：", attention_mask)
print("labels：", labels)

torch.manual_seed(42)
model = MiniLM(vocabulary_size, hidden_size=4, num_heads=2, num_kv_heads=1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

for step in range(1, 301):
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

run_dir = Path(__file__).resolve().parent / "runs" / "learning-06-pretrain"
run_dir.mkdir(parents=True, exist_ok=True)

weights_path = run_dir / "weights.pt"
torch.save(model.state_dict(), weights_path)
print(f"预训练权重已保存：{weights_path}")

model.eval()
correct = 0


def generate_completion(prompt, max_new_tokens=3):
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
