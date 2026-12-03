import torch
from torch import nn
from torch.nn import functional as F

class MiniLM(nn.Module):
    def __init__(
        self, vocabulary_size, hidden_size, num_heads=1, num_kv_heads=None,
        moe_num_experts=None, moe_top_k=2, moe_aux_weight=0.01,
    ):
        super().__init__()
        if num_heads < 1 or hidden_size % num_heads != 0:
            raise ValueError("头数必须为正，且 hidden_size 必须能被头数整除")
        if num_kv_heads is None:
            num_kv_heads = num_heads
        if num_kv_heads < 1 or num_heads % num_kv_heads != 0:
            raise ValueError("K/V 头数必须为正，且能整除 Q 头数")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        if self.head_dim % 2 != 0:
            raise ValueError("RoPE 要求每个头的维度是偶数")

        self.queries_per_kv_head = num_heads // num_kv_heads
        kv_size = num_kv_heads * self.head_dim

        self.embedding = nn.Embedding(vocabulary_size, hidden_size)
        self.attention_norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, kv_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, kv_size, bias=False)

        ffn_hidden_size = hidden_size * 2
        self.ffn_norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.gate_proj = nn.Linear(hidden_size, ffn_hidden_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, ffn_hidden_size, bias=False)
        self.down_proj = nn.Linear(ffn_hidden_size, hidden_size, bias=False)

        self.final_norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.lm_head = nn.Linear(hidden_size, vocabulary_size, bias=False)
        self.lm_head.weight = self.embedding.weight

        # 默认仍使用原三块 FFN 权重，旧 state_dict 可以严格加载。
        self.moe = None
        if moe_num_experts is not None:
            from moe import convert_ffn_to_moe
            convert_ffn_to_moe(self, moe_num_experts, moe_top_k, moe_aux_weight)

    def forward(self, input_ids, attention_mask=None, *, past_kv=None, use_cache=False):
        batch_size, sequence_length = input_ids.shape
        past_length = 0 if past_kv is None else past_kv[0].shape[-2]
        head_shape = (batch_size, sequence_length, self.num_heads, self.head_dim)
        kv_shape = (batch_size, sequence_length, self.num_kv_heads, self.head_dim)
        token_vectors = self.embedding(input_ids)

        attention_input = self.attention_norm(token_vectors)
        query = self.q_proj(attention_input)
        key = self.k_proj(attention_input)
        value = self.v_proj(attention_input)

        # [批次, 位置, 特征] → [批次, 头, 位置, 每头特征]
        query = query.reshape(head_shape).transpose(1, 2)
        key = key.reshape(kv_shape).transpose(1, 2)
        value = value.reshape(kv_shape).transpose(1, 2)

        positions = torch.arange(
            past_length, past_length + sequence_length, device=query.device
        )
        pair_indices = torch.arange(
            0, self.head_dim, 2, device=query.device, dtype=torch.float32
        )
        inv_freq = 10000.0 ** (-pair_indices / self.head_dim)
        angles = positions[:, None] * inv_freq[None, :]
        cos = angles.cos().to(query.dtype)
        sin = angles.sin().to(query.dtype)

        query = apply_rope(query, cos, sin)
        key = apply_rope(key, cos, sin)
        if past_kv is not None:
            past_key, past_value = past_kv
            key = torch.cat((past_key, key), dim=-2)
            value = torch.cat((past_value, value), dim=-2)
        present_kv = (key, value)
        key = torch.repeat_interleave(key, self.queries_per_kv_head, dim=1)
        value = torch.repeat_interleave(value, self.queries_per_kv_head, dim=1)


        transposed_key = key.transpose(-2, -1)
        attention_scores = query @ transposed_key
        attention_scores = attention_scores / (self.head_dim ** 0.5)

        key_positions = torch.arange(key.shape[-2], device=input_ids.device)
        future_positions = key_positions[None, :] > positions[:, None]
        masked_scores = attention_scores.masked_fill(
            future_positions, float("-inf")
        )

        if attention_mask is not None:
            key_mask = attention_mask[:, None, None, :]
            padding_positions = key_mask == 0
            masked_scores = masked_scores.masked_fill(
                padding_positions, float("-inf")
            )

        attention_weights = torch.softmax(masked_scores, dim=-1)
        context = attention_weights @ value

        # 先把位置轴换回来，再拼接同一位置的两个头。
        context = context.transpose(1, 2)
        context = context.reshape(batch_size, sequence_length, self.hidden_size)
        hidden_states = token_vectors + context

        ffn_input = self.ffn_norm(hidden_states)
        if self.moe is None:
            gate = F.silu(self.gate_proj(ffn_input))
            up = self.up_proj(ffn_input)
            gated_features = gate * up
            ffn_output = self.down_proj(gated_features)
        else:
            # 有缓存时 mask 覆盖历史+当前位置，FFN 只处理当前输入。
            token_mask = None if attention_mask is None else attention_mask[:, -sequence_length:]
            ffn_output = self.moe(ffn_input, token_mask)

        hidden_states = hidden_states + ffn_output
        output_states = self.final_norm(hidden_states)
        logits = self.lm_head(output_states)
        if use_cache:
            return logits, present_kv
        return logits

# 旋转位置编码（RoPE）函数
def apply_rope(x, cos, sin):
    first_half, second_half = x.chunk(2, dim=-1)
    rotated_first = first_half * cos - second_half * sin
    rotated_second = first_half * sin + second_half * cos
    return torch.cat((rotated_first, rotated_second), dim=-1)
