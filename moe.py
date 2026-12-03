"""第13章：复用已学 SwiGLU，按 token 选择并派发专家。"""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


class SwiGLUExpert(nn.Module):
    def __init__(self, gate_proj, up_proj, down_proj):
        super().__init__()
        self.gate_proj = deepcopy(gate_proj)
        self.up_proj = deepcopy(up_proj)
        self.down_proj = deepcopy(down_proj)

    def forward(self, x):
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


class SparseMoE(nn.Module):
    """aux_loss 已乘 aux_weight；有效 token 路由统计保存在 last_route_metrics。"""
    def __init__(self, gate_proj, up_proj, down_proj,
                 num_experts=3, top_k=2, aux_weight=0.01):
        super().__init__()
        if num_experts < 1 or not 1 <= top_k <= num_experts:
            raise ValueError("专家数必须为正，且 1 <= top_k <= 专家数")
        if aux_weight < 0:
            raise ValueError("负载均衡权重不能为负")
        self.top_k = top_k
        self.aux_weight = aux_weight
        self.router = nn.Linear(gate_proj.in_features, num_experts, bias=False)
        self.experts = nn.ModuleList([
            SwiGLUExpert(gate_proj, up_proj, down_proj)
            for _ in range(num_experts)
        ])
        self.aux_loss = None
        self.last_route_metrics = None

    def forward(self, x, token_mask=None):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        if token_mask is None:
            valid = torch.ones(flat.shape[0], device=x.device, dtype=torch.bool)
        else:
            if tuple(token_mask.shape) != tuple(shape[:-1]):
                raise ValueError("MoE token_mask 必须与输入的批次/位置轴一致")
            valid = token_mask.reshape(-1).to(device=x.device, dtype=torch.bool)
        valid_rows = valid.nonzero(as_tuple=True)[0]
        if valid_rows.numel() == 0:
            # 缓存推理可以仅收到当前 PAD；历史 key 仍可能有效。
            # 跳过全部专家，FFN 返回零，残差路径继续正常计算。
            zero = flat[valid_rows].sum()
            self.aux_loss = zero
            self.last_route_metrics = {
                "valid_tokens": 0,
                "assignment_counts": [0] * len(self.experts),
                "assignment_fractions": [0.0] * len(self.experts),
                "mean_probabilities": [0.0] * len(self.experts),
                "router_entropy": 0.0,
                "experts_called": [],
                "first_token": None,
            }
            return torch.zeros_like(x) + zero

        # 先去掉 PAD，再打分、选专家；不会调用未被选中的专家。
        inputs = flat[valid_rows]
        router_logits = self.router(inputs)
        probabilities = router_logits.softmax(dim=-1)
        selected, indices = probabilities.topk(self.top_k, dim=-1)
        weights = selected / selected.sum(dim=-1, keepdim=True)
        mixed = torch.zeros_like(inputs)
        experts_called = []
        for expert_id, expert in enumerate(self.experts):
            rows, slots = (indices == expert_id).nonzero(as_tuple=True)
            if rows.numel() == 0:
                continue
            experts_called.append(expert_id)
            outputs = expert(inputs[rows])
            contributions = outputs * weights[rows, slots, None]
            mixed = mixed.index_add(0, rows, contributions)
        output = torch.zeros_like(flat).index_copy(0, valid_rows, mixed)

        # 离散频率不求导；平均概率保留梯度，给 router 提供均衡信号。
        counts = torch.bincount(indices.flatten(), minlength=len(self.experts))
        frequency = counts.to(probabilities.dtype) / indices.numel()
        average_probability = probabilities.mean(dim=0)
        self.aux_loss = self.aux_weight * len(self.experts) * (
            frequency * average_probability
        ).sum()
        entropy = -(probabilities * probabilities.clamp_min(
            torch.finfo(probabilities.dtype).tiny
        ).log()).sum(dim=-1).mean()
        self.last_route_metrics = {
            "valid_tokens": int(valid_rows.numel()),
            "assignment_counts": counts.detach().cpu().tolist(),
            "assignment_fractions": frequency.detach().cpu().tolist(),
            "mean_probabilities": average_probability.detach().cpu().tolist(),
            "router_entropy": entropy.detach().item(),
            "experts_called": experts_called,
            "first_token": {
                "flat_position": valid_rows[0].item(),
                "input": inputs[0].detach().cpu().tolist(),
                "router_logits": router_logits[0].detach().cpu().tolist(),
                "probabilities": probabilities[0].detach().cpu().tolist(),
                "expert_ids": indices[0].detach().cpu().tolist(),
                "weights": weights[0].detach().cpu().tolist(),
            },
        }
        return output.reshape(shape)


def convert_ffn_to_moe(model, num_experts=3, top_k=2, aux_weight=0.01):
    """先加载 dense 权重，再复制 FFN；保存包时同步记录 MoE 构造配置。"""
    if getattr(model, "moe", None) is not None:
        raise ValueError("模型已经启用 MoE")
    layer = SparseMoE(model.gate_proj, model.up_proj, model.down_proj,
                      num_experts, top_k, aux_weight)
    layer.to(device=model.gate_proj.weight.device, dtype=model.gate_proj.weight.dtype)
    model.moe = layer
    # 避免保留不再执行的 dense 参数；专家持有各自独立的深拷贝。
    del model.gate_proj
    del model.up_proj
    del model.down_proj
    return layer
