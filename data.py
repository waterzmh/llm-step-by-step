import torch
from torch.nn.utils.rnn import pad_sequence
import json

def encode(text, token_to_id):
    tokens = text.split()
    token_ids = [token_to_id["<bos>"]]

    for token in tokens:
        if token not in token_to_id:
            raise ValueError(f"词表中没有这个token：{token}")
        token_id = token_to_id[token]
        token_ids.append(token_id)

    token_ids.append(token_to_id["<eos>"])
    return token_ids

def build_batch(texts, token_to_id):
    if not texts:
        raise ValueError("至少需要一条文本")

    sequences = []
    max_length = 0
    for text in texts:
        ids = encode(text, token_to_id)
        sequences.append(ids)
        max_length = max(max_length, len(ids))

    pad_id = token_to_id["<pad>"]
    input_rows = []
    mask_rows = []
    label_rows = []

    for ids in sequences:
        padding_length = max_length - len(ids)
        input_rows.append(ids + [pad_id] * padding_length)
        mask_rows.append([1] * len(ids) + [0] * padding_length)
        label_rows.append(ids + [-100] * padding_length)

    input_ids = torch.tensor(input_rows, dtype=torch.long)
    attention_mask = torch.tensor(mask_rows, dtype=torch.long)
    labels = torch.tensor(label_rows, dtype=torch.long)
    return input_ids, attention_mask, labels

def encode_completion(prompt, completion, token_to_id):
    prompt_ids = encode(prompt, token_to_id)[:-1]
    completion_ids = encode(completion, token_to_id)[1:]

    ids = prompt_ids + completion_ids
    labels = [-100] * len(prompt_ids) + completion_ids
    return ids, labels

def load_completion_samples(path):
    with path.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    if not records:
        raise ValueError(f"语料文件没有样本：{path}")
    return [(row["prompt"], row["answer"]) for row in records]


def pad_completion_batch(encoded_batch, pad_id):
    input_rows = [torch.tensor(ids, dtype=torch.long) for ids, _ in encoded_batch]
    label_rows = [torch.tensor(labels, dtype=torch.long) for _, labels in encoded_batch]
    mask_rows = [torch.ones_like(ids) for ids in input_rows]

    input_ids = pad_sequence(input_rows, batch_first=True, padding_value=pad_id)
    attention_mask = pad_sequence(mask_rows, batch_first=True, padding_value=0)
    labels = pad_sequence(label_rows, batch_first=True, padding_value=-100)
    return input_ids, attention_mask, labels