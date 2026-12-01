"""用当前 MiniLM 真正采样回答；EOS 与长度上限均结束本次教学 episode。"""

import torch

from data import encode, pad_completion_batch


def sample_rollouts(model, samples, token_to_id, group_size, max_new_tokens, generator):
    """保留采样时的 logp；不补正确答案，不重采样直到出现成功回答。"""
    rollouts = []
    model.eval()
    with torch.no_grad():
        for group_index, (prompt, answer) in enumerate(samples):
            prompt_ids = encode(prompt, token_to_id)[:-1]
            expected_ids = encode(answer, token_to_id)[1:]
            for _ in range(group_size):
                sequence = list(prompt_ids)
                generated_ids = []
                old_logp = []
                for _ in range(max_new_tokens):
                    input_ids = torch.tensor([sequence], dtype=torch.long)
                    logits = model(input_ids)[0, -1]
                    logp = logits.log_softmax(dim=-1)
                    next_id = torch.multinomial(logp.exp(), 1, generator=generator).item()
                    generated_ids.append(next_id)
                    old_logp.append(logp[next_id].item())
                    sequence.append(next_id)
                    if next_id == token_to_id["<eos>"]:
                        break
                rollouts.append(
                    {
                        "group_index": group_index,
                        "prompt": prompt,
                        "expected_ids": expected_ids,
                        "prompt_ids": prompt_ids,
                        "generated_ids": generated_ids,
                        "old_logp": old_logp,
                        "reward": float(generated_ids == expected_ids),
                        "finish_reason": "eos" if generated_ids[-1] == token_to_id["<eos>"] else "length",
                    }
                )
    return rollouts


def rollout_batch(rollouts, pad_id):
    """第 t 列 logp 给 input_ids 的 t+1 位置打分，prompt 与尾部 PAD 不计分。"""
    encoded = []
    for row in rollouts:
        prompt_ids = row["prompt_ids"]
        generated_ids = row["generated_ids"]
        ids = prompt_ids + generated_ids
        labels = [-100] * len(prompt_ids) + generated_ids
        encoded.append((ids, labels))
    input_ids, attention_mask, labels = pad_completion_batch(encoded, pad_id)
    old_logp = torch.zeros_like(labels[:, 1:], dtype=torch.float32)
    for index, row in enumerate(rollouts):
        start = len(row["prompt_ids"]) - 1
        stop = start + len(row["generated_ids"])
        old_logp[index, start:stop] = torch.tensor(row["old_logp"])
    rewards = torch.tensor([row["reward"] for row in rollouts], dtype=torch.float32)
    return input_ids, attention_mask, labels, old_logp, rewards


def group_advantages(rewards, group_size):
    """使用总体标准差；全同奖励的组给零优势，明确保留其无偏好信号的事实。"""
    groups = rewards.reshape(-1, group_size)
    centered = groups - groups.mean(dim=1, keepdim=True)
    standard_deviation = groups.std(dim=1, keepdim=True, correction=0)
    normalized = centered / standard_deviation.clamp_min(1e-8)
    return normalized.reshape(-1)


def sequence_mean(values, mask):
    """先对每条回答的有效 token 求平均，再在回答间求平均。"""
    lengths = mask.sum(dim=1)
    if (lengths == 0).any():
        raise ValueError("每条 rollout 必须包含至少一个回答 token")
    totals = (values * mask).sum(dim=1)
    return (totals / lengths).mean()
