import argparse
from pathlib import Path

import torch

from generation import generate_completion
from model import MiniLM


parser = argparse.ArgumentParser()
parser.add_argument("prompt")
parser.add_argument("--trace", action="store_true")
parser.add_argument("--kv-cache", action="store_true")
parser.add_argument("--max-new-tokens", type=int, default=6)
args = parser.parse_args()
if args.max_new_tokens < 1:
    parser.error("--max-new-tokens 必须大于 0")

run_dir = Path(__file__).resolve().parent / "runs" / "learning-08-inference"
checkpoint = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)

model = MiniLM(**checkpoint["model_config"])
model.load_state_dict(checkpoint["model_state_dict"])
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