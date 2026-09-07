##  AnkiLearn — a ~10.7M param Transformer, trained from scratch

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
   
Swapped the 6-sentence toy corpus for a real one, per your spec:

```
prepare_corpus.py   -> downloads, cleans, dedups, mixes genres -> data/corpus.txt
data/raw/*.txt       -> per-book cleaned text, kept for inspection
data/corpus.txt      -> final concatenated training corpus
```

**Sources.** Two, both reachable from a network-restricted sandbox (no direct
access to gutenberg.org or standardebooks.org here — happy to point this at
those directly on your own machine, the cleaning logic doesn't care where the
text came from):
- **GITenberg** (`github.com/GITenberg`) — individual Gutenberg books mirrored
  one-per-GitHub-repo, fetched via `raw.githubusercontent.com`. 20 titles
  targeted, hand-picked across the genre mix you specified; 3-4 URLs 404'd
  (my slug guesses were wrong, e.g. Frankenstein, Origin of Species, Walden)
  and were dropped — `prepare_corpus.py` skips failed downloads gracefully
  rather than crashing, so it's easy to add corrected URLs later.
- **NLTK's Gutenberg sample bundle** — 18 pre-selected books from
  `nltk_data` on GitHub, used to fill genre gaps (poetry, plays) that the
  GITenberg guesses missed.

**Result:** 38 documents, **22.8 MB**, this genre mix:

```
fiction              22
philosophy            4
plays                 3
history               3
poetry                3
science               1
essays                1
religious_history     1   (King James Bible)
```

Lower than your 40/20/15/10/10/5 target on science/essays specifically —
only 1 confirmed science title and 1 essay title downloaded cleanly. Easy to
fix: add more `Source(...)` entries to the `SOURCES` list in
`prepare_corpus.py` (verify the GITenberg URL 200s first, the pattern is
`raw.githubusercontent.com/GITenberg/{Title-Slug}_{gutenberg_id}/master/{gutenberg_id}.txt`).

**Cleaning pipeline** (all in `prepare_corpus.py`):
1. Strip Gutenberg header/footer via regex on the `*** START/END OF ... ***`
   markers (handles old- and new-style markers).
2. Decode with a `utf-8 → cp1252 → latin-1` fallback chain instead of
   blind `errors="replace"`, to avoid `<0xef><0xbf><0xbd>` mojibake junk.
3. Normalize line endings, strip trailing whitespace, collapse 3+ blank
   lines to 1, drop stray control bytes (Gutenberg files often end with a
   `\x1a` SUB byte).
4. Drop documents under 2,000 characters (failed/stub downloads).
5. **Cross-document paragraph dedup**: any paragraph appearing near-
   identically in 3+ different books gets dropped everywhere — this is
   what actually removes repeated license text and transcriber's notes
   without needing to hand-write more boilerplate patterns.
6. Exact whole-document dedup as a defensive backstop.
7. Shuffle **document order** (not line/paragraph order) so genres
   interleave through the corpus, while each book's internal chapter order
   stays intact.
8. Concatenate with a `<<<BOOK: Title>>>` marker between books — preserves
   book/chapter boundaries as actual text the model can learn to predict
   (it'll start putting these markers in its own generations once trained,
   which is a nice signal it's learned document structure).

Verified after cleaning: 101 unique characters (up from 65 on the toy
corpus — real prose has accented names, more punctuation), **zero** leftover
control/replacement characters, and only 4 residual mentions of "Project
Gutenberg" corpus-wide — all legitimate in-book editorial notes (e.g. a
translator's preface in *Relativity*), not license boilerplate.

**`train.py` changes:** added `--val_frac` (default `0.05`, replacing the
old hardcoded 90/10 split) so the 95/5 split you wanted is a flag, not a
code edit. `--corpus` and `--out_dir` were already parameterized, so
`data/corpus.txt` + `checkpoints/real_model` need no code changes, just the
CLI args you already wrote.

### block_size=256 — the honest throughput numbers

Verified correct end-to-end (ran a few real iterations, then interrupted
and resumed from checkpoint — optimizer state and LR schedule picked back
up exactly right). But block_size 256 is **not free**: attention cost
scales with T², so going from 64→256 tokens of context is a much bigger
jump in compute than it looks.

Measured on this sandbox's CPU (1 core, no GPU) at your exact planned
config (10.78M params, batch=32, block=256):

```
21.1 sec / iteration
  2,000 iters -> ~12 hours
  5,000 iters -> ~29 hours
 20,000 iters -> ~117 hours (~5 days)
```

Your 20k-iter command as written isn't realistic on 1 CPU core. Options,
roughly in order of preference:

1. **Run it on a GPU** — even a modest one (e.g. a free Colab T4) does this
   in the ballpark of minutes-to-an-hour instead of days; this is the real
   fix, not a workaround.
2. **Cut block_size to 128** — roughly halves the T² attention cost;
   probably the best CPU-only compromise since it's still 2x your old
   context and the corpus is now large enough to benefit from it.
3. **Cut max_iters** — 2,000-3,000 iters at block=256 (~12-18 hrs) will
   show real learning on this corpus size, just not full convergence.
4. **Gradient accumulation with a smaller physical batch** — same effective
   batch size, lower peak memory, doesn't help wall-clock time on CPU though.

Whatever you pick, `--resume` makes it safe to run in chunks (overnight,
across multiple sessions, etc.) exactly like we did for the toy run — same
command, same `--out_dir`, add `--resume`.

---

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
