import torch

from data import encode


def iter_completion(
    model, input_ids, eos_id, max_new_tokens=6, trace=False, use_cache=False
):
    """生成一个 token 就交给调用者，再在下一次迭代继续。"""
    sequence = list(input_ids)
    past_kv = None

    for step in range(1, max_new_tokens + 1):
        step_ids = sequence if past_kv is None else sequence[-1:]
        prefix = torch.tensor([step_ids], dtype=torch.long)

        # no_grad 只覆盖本步计算，yield 前退出当前线程的上下文。
        with torch.no_grad():
            if use_cache:
                logits, past_kv = model(prefix, past_kv=past_kv, use_cache=True)
            else:
                logits = model(prefix)
            next_id = logits[0, -1].argmax().item()

        if trace:
            print(f"第 {step} 步 | 输入 {prefix.shape[1]} 个 token | logits {list(logits.shape)}")

        sequence.append(next_id)
        yield next_id
        if next_id == eos_id:
            break


def generate_completion(
    model, prompt, token_to_id=None, max_new_tokens=6, trace=False, use_cache=False
):
    input_ids = encode(prompt, token_to_id)[:-1]
    return list(
        iter_completion(
            model,
            input_ids,
            token_to_id["<eos>"],
            max_new_tokens=max_new_tokens,
            trace=trace,
            use_cache=use_cache,
        )
    )
