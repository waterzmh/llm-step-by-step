import hashlib
import math
from pathlib import Path

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base, rank=1, alpha=1.0):
        super().__init__()
        if rank <= 0 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("rank 和 alpha 必须为正，alpha 必须有限")
        self.base = base
        self.rank = rank
        self.alpha = alpha
        options = {"device": base.weight.device, "dtype": base.weight.dtype}

        self.lora_a = nn.Linear(base.in_features, rank, bias=False, **options)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False, **options)
        nn.init.zeros_(self.lora_b.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * self.lora_b(self.lora_a(x))


def attach_q_lora(model, rank=1, alpha=1.0):
    layer = LoRALinear(model.q_proj, rank=rank, alpha=alpha)
    model.requires_grad_(False)
    model.q_proj = layer
    return layer


def base_fingerprint(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save_q_adapter(path, model, base_path):
    layer = model.q_proj
    torch.save(
        {
            "target": "q_proj",
            "rank": layer.rank,
            "alpha": layer.alpha,
            "base_sha256": base_fingerprint(base_path),
            "lora_a": layer.lora_a.weight.detach().cpu(),
            "lora_b": layer.lora_b.weight.detach().cpu(),
        },
        path,
    )


def load_q_adapter(path, model, base_path):
    adapter = torch.load(path, map_location="cpu", weights_only=True)
    if adapter["target"] != "q_proj" or adapter["base_sha256"] != base_fingerprint(base_path):
        raise ValueError("LoRA 适配器的目标层或基座权重不匹配")

    # 先在独立包装层校验形状，成功后再替换模型的投影层。
    layer = LoRALinear(model.q_proj, rank=adapter["rank"], alpha=adapter["alpha"])
    layer.lora_a.load_state_dict({"weight": adapter["lora_a"]})
    layer.lora_b.load_state_dict({"weight": adapter["lora_b"]})
    model.requires_grad_(False)
    model.q_proj = layer
    return layer
