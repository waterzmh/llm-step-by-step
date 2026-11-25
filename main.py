import torch
from torch.nn import functional as F

from model import MiniLM

vocabulary = ["<bos>", "我", "爱", "学习", "。", "你", "模型", "<eos>"]
vocabulary_size = len(vocabulary)
input_ids = torch.tensor([[0, 1, 2, 3, 4, 7]], dtype=torch.long)

torch.manual_seed(42)
model = MiniLM(vocabulary_size, hidden_size=4)
optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

for step in range(1, 11):
    optimizer.zero_grad(set_to_none=True)

    logits = model(input_ids)
    prediction_logits = logits[:, :-1, :]
    target_ids = input_ids[:, 1:]

    flat_logits = prediction_logits.reshape(-1, vocabulary_size)
    flat_targets = target_ids.reshape(-1)
    loss = F.cross_entropy(flat_logits, flat_targets)

    loss_value = loss.item()
    loss.backward()
    optimizer.step()
    print(f"第{step:02d}轮 | 更新前loss：{loss_value:.6f}")


model.eval()
prompt_ids = input_ids[:, :2]  # <bos> 我

with torch.no_grad():
    prompt_logits = model(prompt_ids)

last_logits = prompt_logits[0, -1]
predicted_id_tensor = torch.argmax(last_logits)
predicted_id = predicted_id_tensor.item()
predicted_token = vocabulary[predicted_id]

print("预测编号：", predicted_id)
print("预测的下一个token：", predicted_token)