import torch
from torch.nn import functional as F


def completion_log_probs(model, input_ids, attention_mask, labels):
    """下一位置对齐，只保留回答（包括 EOS）的 token log 概率。"""
    if input_ids.ndim != 2 or input_ids.shape[1] < 2:
        raise ValueError("输入必须是至少含两个位置的 [B,T] 张量")
    if labels.shape != input_ids.shape or attention_mask.shape != input_ids.shape:
        raise ValueError("input_ids、attention_mask 和 labels 的形状必须相同")

    logits = model(input_ids, attention_mask=attention_mask)
    prediction_logits = logits[:, :-1, :]
    target_ids = labels[:, 1:]
    response_mask = (target_ids != -100) & attention_mask[:, 1:].bool()
    if not response_mask.any(dim=-1).all():
        raise ValueError("每条序列至少要有一个有效回答 token")

    # -100 不是词表编号；先替换为合法索引，取值后再屏蔽。
    safe_target_ids = target_ids.masked_fill(~response_mask, 0)
    log_probs = F.log_softmax(prediction_logits, dim=-1)
    token_log_probs = log_probs.gather(-1, safe_target_ids.unsqueeze(-1))
    token_log_probs = token_log_probs.squeeze(-1)
    token_log_probs = token_log_probs.masked_fill(~response_mask, 0.0)
    return token_log_probs, response_mask
