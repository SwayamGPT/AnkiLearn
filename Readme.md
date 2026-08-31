# nanoGPT-char — a ~10.7M param Transformer, trained from scratch

A minimal, heavily-commented GPT trained on Tiny Shakespeare (char-level).
Everything you asked to learn is implemented here — read the files in this
order, they build on each other.

## Files

| File | Concept | What to read |
|---|---|---|
| `tokenizer.py` | **Tokenization** | Char-level vocab, encode/decode |
| `model.py` | **Embeddings, Attention, Causal masking** | `GPT` (embeddings), `CausalSelfAttention` (attention + mask), `Block` (residuals) |
| `train.py` | **Loss, Backprop, Optimizer, Checkpointing** | `get_batch`, `model(x,y)`→loss, `loss.backward()`, AdamW, `save_checkpoint`/`--resume` |
| `generate.py` | Sampling from a trained checkpoint | autoregressive decoding |

## Concept → code map

- **Tokenization**: `tokenizer.py`. Every unique character = one token id.
  `vocab_size = 65` for this corpus. Real LLMs use subword BPE instead
  (bigger vocab, shorter sequences) but the mechanics — string ↔ ids — are
  the same idea.
- **Embeddings**: `GPT.__init__` — `token_emb` (id → vector) and `pos_emb`
  (position → vector), summed together. This is the *only* place raw token
  ids touch the network; everything downstream operates on vectors.
- **Attention**: `CausalSelfAttention.forward`. Q, K, V projections, scaled
  dot-product scores, softmax, weighted sum of values. Multi-head = do this
  in parallel in several smaller subspaces.
- **Causal masking**: the `causal_mask` buffer (lower-triangular) and the
  `masked_fill(..., -inf)` line — this is what makes it a *language model*
  (can't see the future) rather than a bidirectional encoder like BERT.
- **Loss**: `F.cross_entropy` in `GPT.forward` — compares predicted
  next-character distribution against the actual next character. The
  "labels" are just the input shifted by one position (`get_batch` in
  `train.py`) — no manual labeling needed, text labels itself.
- **Backpropagation**: `loss.backward()` in `train.py`. PyTorch's autograd
  walks the computation graph built during the forward pass and computes
  `d(loss)/d(param)` for every parameter via the chain rule. You never write
  derivative math by hand — but every operation in `model.py` is
  differentiable, which is why it works.
- **Optimizer**: `torch.optim.AdamW` — momentum + adaptive per-parameter
  step sizes + decoupled weight decay, with a cosine LR schedule with
  warmup (`get_lr`). Standard transformer training recipe.
- **Checkpointing**: `save_checkpoint`/`--resume` in `train.py`. Saves model
  weights, optimizer state (so Adam's momentum isn't lost), iteration
  number, and config in one `.pt` file. `best.pt` tracks lowest val loss
  separately from `ckpt.pt` (latest). This was tested live: training was
  interrupted and resumed 3 times and picked up exactly where it left off,
  including the LR schedule position.

## What we actually ran

Config: 6 layers, 6 heads, 384 embedding dim, block_size 64 → **10.70M
params**. Trained on CPU (1 core available in this sandbox, ~1.5s/iter),
so we ran it in short timed bursts with `--resume` between them:

```
iter   0 | train_loss 4.34 | val_loss 4.30   (≈ln(65)=4.17, i.e. random guessing)
iter  50 | train_loss 2.74 | val_loss 2.71
iter 100 | train_loss 2.48 | val_loss 2.49
iter 200 | train_loss 2.35 | val_loss 2.33
iter 300 | train_loss 2.14 | val_loss 2.19
iter 400 | train_loss 1.96 | val_loss 2.13   <- train/val gap widening = light overfitting starting
```

Sample at iter 350 (temperature 0.8, top_k 40):
```
ROMEO:
I dimainste, an if this will an hels? Buttistay,
...
GARELIUS:
As nothath lay, comtiord manst
```
Already correct *structure* (character names in caps + colon, verse-like
line breaks, punctuation) despite not-yet-real words — exactly what you'd
expect this early in training on a tiny model/corpus.

## Continue training yourself

This was capped at ~400 iterations for a live demo. To actually converge
(val loss keeps dropping meaningfully to ~1500-2000 iters on this corpus/size),
just keep resuming:

```bash
python3 train.py --n_layer 6 --n_head 6 --n_embd 384 --block_size 64 \
  --batch_size 32 --max_iters 2000 --eval_interval 100 --ckpt_interval 100 \
  --out_dir checkpoints --resume
```

Run that repeatedly (or in one long-lived process if you have more than one
CPU core / a GPU) — it'll keep resuming from `checkpoints/ckpt.pt` each time.
On a GPU this whole run takes a couple of minutes instead of an hour.

Then sample:
```bash
python3 generate.py --ckpt checkpoints/best.pt --tokenizer checkpoints/tokenizer.json \
  --prompt "ROMEO:" --max_new_tokens 300 --temperature 0.8 --top_k 40
```

## Where to push next (in order of learning value)

1. **Watch the train/val gap** — it's already opening slightly at iter 400.
   Try increasing `--dropout` or lowering `--n_embd` and see the effect.
2. **Swap in your own corpus** — replace `corpus.txt` with anything (code,
   your notes, another book). Char-level tokenizer needs zero changes.
3. **Try BPE tokenization** — swap `tokenizer.py` for `tiktoken` and watch
   `vocab_size` jump from 65 to ~50k; you'll need to shrink `block_size` or
   the embedding table dominates param count.
4. **KV-cache generation** — `generate.py` currently recomputes attention
   over the whole context every step; a KV cache (standard in real inference
   servers) avoids that.
5. **Multi-query / grouped-query attention** — modify `CausalSelfAttention`
   to share K/V heads across Q heads; see how few heads you can get away
   with before quality drops.