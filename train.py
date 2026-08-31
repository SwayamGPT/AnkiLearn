"""
TRAINING LOOP
=============
Ties everything together: data batching -> forward pass -> loss -> BACKPROP ->
OPTIMIZER step -> repeat, with periodic CHECKPOINTING so you can stop/resume
and keep the best model.

BACKPROPAGATION (in one paragraph): the forward pass builds a graph of every
tensor operation used to compute `loss`. `loss.backward()` walks that graph
in reverse, applying the chain rule at every node to compute d(loss)/d(param)
for every parameter in the model -- i.e. "how much would the loss change if
I nudged this parameter a tiny bit". PyTorch's autograd does this
automatically; you never write the derivative math by hand. Each parameter's
`.grad` field accumulates this gradient.

OPTIMIZER: given the gradients, the optimizer decides how to actually update
the parameters. Plain SGD would do `param -= lr * grad`. We use AdamW, which
additionally keeps running averages of the gradient (momentum) and of the
squared gradient (adaptive per-parameter learning rate), plus decoupled
weight decay for regularization -- the standard choice for transformers.
"""

import argparse
import math
import os
import time

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer


def get_batch(data, block_size, batch_size, device):
    """
    Sample `batch_size` random windows of length `block_size` from `data`.
    x = the window itself; y = the same window shifted one position to the
    right (i.e. "the next character at every position") -- that's the
    self-supervised target, no labeling needed, the text labels itself.
    """
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, data, block_size, batch_size, device, eval_iters=50):
    model.eval()
    losses = torch.zeros(eval_iters)
    for k in range(eval_iters):
        x, y = get_batch(data, block_size, batch_size, device)
        _, loss = model(x, y)
        losses[k] = loss.item()
    model.train()
    return losses.mean().item()


def get_lr(step, warmup_iters, lr_decay_iters, max_lr, min_lr):
    """Cosine LR schedule with linear warmup -- standard for transformer training."""
    if step < warmup_iters:
        return max_lr * (step + 1) / warmup_iters
    if step > lr_decay_iters:
        return min_lr
    decay_ratio = (step - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", type=str, default="corpus.txt")
    p.add_argument("--out_dir", type=str, default="checkpoints")
    p.add_argument("--n_layer", type=int, default=8)
    p.add_argument("--n_head", type=int, default=8)
    p.add_argument("--n_embd", type=int, default=512)
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_iters", type=int, default=3000)
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--ckpt_interval", type=int, default=500)
    p.add_argument("--max_lr", type=float, default=3e-4)
    p.add_argument("--min_lr", type=float, default=3e-5)
    p.add_argument("--warmup_iters", type=int, default=200)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--val_frac", type=float, default=0.05, help="fraction of data held out for validation")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(1337)

    # ---- data + tokenizer ----
    text = open(args.corpus).read()
    tok_path = os.path.join(args.out_dir, "tokenizer.json")
    if os.path.exists(tok_path):
        tokenizer = CharTokenizer.load(tok_path)
    else:
        tokenizer = CharTokenizer(text)
        tokenizer.save(tok_path)

    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    n = int((1.0 - args.val_frac) * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"corpus: {len(data):,} chars | train {len(train_data):,} | val {len(val_data):,}")

    # ---- model ----
    cfg = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(cfg).to(args.device)
    print(f"model: {model.num_params()/1e6:.2f}M params, device={args.device}")

    # ---- optimizer ----
    # AdamW: Adam with decoupled weight decay. betas=(0.9, 0.95) is the common
    # transformer choice (nanoGPT/GPT-2 style) rather than the Adam default (0.9, 0.999).
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.max_lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )

    start_iter = 0
    best_val_loss = float("inf")
    ckpt_path = os.path.join(args.out_dir, "ckpt.pt")

    # ---- CHECKPOINTING: resume ----
    # We save model weights, optimizer state (so momentum/variance buffers
    # aren't reset), the iteration counter, and the config -- everything
    # needed to resume training exactly, or to reconstruct the model for
    # inference-only use later.
    if args.resume and os.path.exists(ckpt_path):
        # weights_only=False: safe here because this is a checkpoint we wrote
        # ourselves, not one downloaded from an untrusted source
        ckpt = torch.load(ckpt_path, map_location=args.device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_iter = ckpt["iter"] + 1
        best_val_loss = ckpt["best_val_loss"]
        print(f"resumed from {ckpt_path} at iter {start_iter}")

    def save_checkpoint(path, it):
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": cfg,
            "iter": it,
            "best_val_loss": best_val_loss,
        }, path)

    # ---- training loop ----
    t0 = time.time()
    for it in range(start_iter, args.max_iters):
        lr = get_lr(it, args.warmup_iters, args.max_iters, args.max_lr, args.min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        xb, yb = get_batch(train_data, args.block_size, args.batch_size, args.device)

        # ---- forward pass ----
        logits, loss = model(xb, yb)

        # ---- backward pass ----
        optimizer.zero_grad(set_to_none=True)  # clear old gradients first
        loss.backward()                        # autograd computes d(loss)/d(param) for every param

        # gradient clipping: rescale gradients if their global norm exceeds
        # grad_clip, to prevent occasional huge updates from destabilizing training
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        # ---- optimizer step ----
        optimizer.step()  # apply the AdamW update rule using the gradients just computed

        if it % args.eval_interval == 0 or it == args.max_iters - 1:
            val_loss = estimate_loss(model, val_data, args.block_size, args.batch_size, args.device)
            dt = time.time() - t0
            print(f"iter {it:5d} | train_loss {loss.item():.4f} | val_loss {val_loss:.4f} "
                  f"| lr {lr:.2e} | {dt:.1f}s")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(os.path.join(args.out_dir, "best.pt"), it)

        if it % args.ckpt_interval == 0 and it > 0:
            save_checkpoint(ckpt_path, it)

    save_checkpoint(ckpt_path, args.max_iters - 1)
    print(f"done. checkpoints in {args.out_dir}/")


if __name__ == "__main__":
    main()