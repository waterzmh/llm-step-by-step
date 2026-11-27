import torch
from torch.nn import functional as F

from model import MiniLM
from data import encode_completion

vocabulary = ["<bos>", "我", "爱", "学习", "。", "你", "模型", "<eos>", "<pad>"]
vocabulary_size = len(vocabulary)

token_to_id = {}
for token_id, token in enumerate(vocabulary):
    token_to_id[token] = token_id

ids, label_ids = encode_completion("我 爱", "学习 。", token_to_id)
input_ids = torch.tensor([ids], dtype=torch.long)
attention_mask = torch.ones_like(input_ids)
labels = torch.tensor([label_ids], dtype=torch.long)

print("input_ids：", input_ids)
print("attention_mask：", attention_mask)
print("labels：", labels)

torch.manual_seed(42)
model = MiniLM(vocabulary_size, hidden_size=4, num_heads=2, num_kv_heads=1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

for step in range(1, 11):
    optimizer.zero_grad(set_to_none=True)

    logits = model(input_ids, attention_mask=attention_mask)
    if step == 1:
        print("训练 logits 形状：", logits.shape)
    prediction_logits = logits[:, :-1, :]
    target_ids = labels[:, 1:]

    flat_logits = prediction_logits.reshape(-1, vocabulary_size)
    flat_targets = target_ids.reshape(-1)
    loss = F.cross_entropy(
        flat_logits, flat_targets, ignore_index=-100
    )

    loss_value = loss.item()
    if step == 1:
        old_weight = model.gate_proj.weight[0, 0].item()

    loss.backward()

    if step == 1:
        gradient = model.gate_proj.weight.grad[0, 0].item()

    optimizer.step()

    if step == 1:
        new_weight = model.gate_proj.weight[0, 0].item()
        print(f"权重：{old_weight:.7f} → {new_weight:.7f}，梯度：{gradient:+.7f}")
    print(f"第{step:02d}轮 | 更新前loss：{loss_value:.6f}")


model.eval()
prompt_ids = input_ids[:1, :3]  # <bos> 我 爱

with torch.no_grad():
    prompt_logits = model(prompt_ids)

last_logits = prompt_logits[0, -1]
predicted_id_tensor = torch.argmax(last_logits)
predicted_id = predicted_id_tensor.item()
predicted_token = vocabulary[predicted_id]

print("预测编号：", predicted_id)
print("预测的下一个token：", predicted_token)

with torch.no_grad():
    eval_logits = model(input_ids, attention_mask=attention_mask)
    predicted_ids = eval_logits[:, :-1, :].argmax(dim=-1)

expected_ids = labels[:, 1:]
valid = expected_ids != -100

current_ids = input_ids[:, :-1][valid].tolist()
predictions = predicted_ids[valid].tolist()
expected = expected_ids[valid].tolist()

for current_id, predicted_id, expected_id in zip(current_ids, predictions, expected):
    print(
        f"{vocabulary[current_id]} → "
        f"预测 {vocabulary[predicted_id]}，目标 {vocabulary[expected_id]}"
    )

correct = (predicted_ids[valid] == expected_ids[valid]).sum().item()
print(f"训练位置命中：{correct}/{len(expected)}")