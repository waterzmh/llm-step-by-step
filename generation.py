import torch
from data import encode
def generate_completion(
    model, prompt, token_to_id=None, max_new_tokens=6, trace=False, use_cache=False
):
    sequence = encode(prompt, token_to_id)[:-1]
    generated_ids = []
    past_kv = None

    with torch.no_grad():
        for step in range(1, max_new_tokens + 1):
            step_ids = sequence if past_kv is None else sequence[-1:]
            prefix = torch.tensor([step_ids], dtype=torch.long)

            if use_cache:
                logits, past_kv = model(prefix, past_kv=past_kv, use_cache=True)
            else:
                logits = model(prefix)

            next_id = logits[0, -1].argmax().item()
            if trace:
                print(f"第 {step} 步 | 输入 {prefix.shape[1]} 个 token | logits {list(logits.shape)}")

            generated_ids.append(next_id)
            sequence.append(next_id)
            if next_id == token_to_id["<eos>"]:
                break

    return generated_ids