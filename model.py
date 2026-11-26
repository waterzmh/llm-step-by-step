import torch
from torch import nn


class MiniLM(nn.Module):
    def __init__(self, vocabulary_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(vocabulary_size, hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.lm_head = nn.Linear(hidden_size, vocabulary_size, bias=False)
        self.lm_head.weight = self.embedding.weight

    def forward(self, input_ids, attention_mask=None):
        token_vectors = self.embedding(input_ids)
        query = self.q_proj(token_vectors)
        key = self.k_proj(token_vectors)
        value = self.v_proj(token_vectors)

        transposed_key = key.transpose(-2, -1)
        attention_scores = query @ transposed_key
        attention_scores = attention_scores / (self.hidden_size ** 0.5)

        sequence_length = input_ids.shape[1]
        all_positions = torch.ones(
            sequence_length, sequence_length, dtype=torch.bool
        )
        future_positions = all_positions.triu(diagonal=1)
        masked_scores = attention_scores.masked_fill(
            future_positions, float("-inf")
        )
        if attention_mask is not None:
            key_mask = attention_mask.unsqueeze(1)
            padding_positions = key_mask == 0
            masked_scores = masked_scores.masked_fill(
                padding_positions, float("-inf")
            )
        attention_weights = torch.softmax(masked_scores, dim=-1)
        context = attention_weights @ value
        logits = self.lm_head(context)
        return logits