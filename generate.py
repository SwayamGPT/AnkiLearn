"""Load a trained checkpoint and sample text from it."""
import argparse
import torch
from model import GPT
from tokenizer import CharTokenizer

p = argparse.ArgumentParser()
p.add_argument("--ckpt", type=str, default="checkpoints/best.pt")
p.add_argument("--tokenizer", type=str, default="checkpoints/tokenizer.json")
p.add_argument("--prompt", type=str, default="\n")
p.add_argument("--max_new_tokens", type=int, default=500)
p.add_argument("--temperature", type=float, default=0.8)
p.add_argument("--top_k", type=int, default=40)
p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()

tokenizer = CharTokenizer.load(args.tokenizer)
ckpt = torch.load(args.ckpt, map_location=args.device, weights_only=False)

model = GPT(ckpt["config"]).to(args.device)
model.load_state_dict(ckpt["model"])
model.eval()
print(f"loaded checkpoint from iter {ckpt['iter']} (best val_loss={ckpt['best_val_loss']:.4f})")

idx = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=args.device)
out = model.generate(idx, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)
print(tokenizer.decode(out[0].tolist()))