import argparse
from pathlib import Path

from artifacts import DEFAULT_MODEL_PATH, load_model_package
from generation import generate_completion
from lora import load_q_adapter


parser = argparse.ArgumentParser()
parser.add_argument("prompt")
parser.add_argument("--trace", action="store_true")
parser.add_argument("--kv-cache", action="store_true")
parser.add_argument("--max-new-tokens", type=int, default=6)
parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
parser.add_argument("--adapter", type=Path)
args = parser.parse_args()
if args.max_new_tokens < 1:
    parser.error("--max-new-tokens 必须大于 0")

model, checkpoint = load_model_package(args.model_path)
if args.adapter is not None:
    load_q_adapter(args.adapter, model, args.model_path)
model.eval()

vocabulary = checkpoint["vocabulary"]
token_to_id = {token: index for index, token in enumerate(vocabulary)}
prompt = f"<user> {args.prompt} <assistant>"

generated_ids = generate_completion(
    model,
    prompt,
    token_to_id,
    max_new_tokens=args.max_new_tokens,
    trace=args.trace,
    use_cache=args.kv_cache,
)
print(" ".join(vocabulary[token_id] for token_id in generated_ids))

if args.trace:
    eos_id = token_to_id["<eos>"]
    finish_reason = "eos" if generated_ids[-1] == eos_id else "length"
    print(f"finish_reason={finish_reason}")
