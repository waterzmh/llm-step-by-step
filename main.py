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
    loss.backward()
    optimizer.step()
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