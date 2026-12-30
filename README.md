# AnkiLearn

A small GPT-style language model written from scratch in PyTorch, with comments that explain each part. It has about 10.7 million parameters in the configuration below, and learns to write one character at a time.

## Files

Read them in this order, since each builds on the last:

| File | What it teaches |
|---|---|
| `tokenizer.py` | Turning text into numbers, one per character |
| `model.py` | Embeddings, attention, causal masking and residual blocks |
| `train.py` | Loss, backpropagation, the optimizer and checkpoints |
| `generate.py` | Writing text with a trained model |
| `prepare corpus.py` | Downloading and cleaning the training books |
| `corpus.txt` | The prepared training text, 22.8 MB |

## Where each idea is in the code

- **Tokenization**: every distinct character is one token. `corpus.txt` has 101. Larger models use subword tokens, but the idea is the same.
- **Embeddings**: `token_emb` and `pos_emb` in `GPT.__init__` turn each character and its position into vectors.
- **Attention**: `CausalSelfAttention.forward` lets each position draw on the ones before it, with several heads in parallel.
- **Causal masking**: `causal_mask` hides the future, which is what makes this a language model.
- **Loss**: `F.cross_entropy` in `GPT.forward` compares each prediction with the real next character.
- **Backpropagation**: `loss.backward()` in `train.py` finds how each parameter affected the loss.
- **Optimizer**: AdamW with warmup and a cosine learning rate schedule (`get_lr`).
- **Checkpoints**: `ckpt.pt` is the latest state, and `best.pt` has the lowest validation loss. Both include the optimizer, so `--resume` continues properly.

## Run it

Needs Python 3.11 or newer.

```bash
pip install -r requirements.txt
```

Train:

```bash
python train.py --n_layer 6 --n_head 6 --n_embd 384 --block_size 64 \
  --batch_size 32 --max_iters 2000 --eval_interval 100 --ckpt_interval 100
```

You can stop at any time and run the same command with `--resume` added. Checkpoints go in `checkpoints/`. The defaults, without these options, are a larger model (8 layers, 512 wide, 256 characters of context).

Generate:

```bash
python generate.py --prompt "ROMEO:" --max_new_tokens 300 --temperature 0.8 --top_k 40
```

Use `--corpus` to train on your own text file, with a new `--out_dir` so that it gets its own tokenizer. `python train.py --help` lists every option.

## Results so far

An early run on Tiny Shakespeare (65 distinct characters), with the training command above, stopped after 400 steps:

| Step | Training loss | Validation loss |
|---|---|---|
| 0 | 4.34 | 4.30 |
| 100 | 2.48 | 2.49 |
| 200 | 2.35 | 2.33 |
| 300 | 2.14 | 2.19 |
| 400 | 1.96 | 2.13 |

At step 350 it had learned the shape of a play, though not real words yet:

```
ROMEO:
I dimainste, an if this will an hels? Buttistay,
```

There are no full training results on the larger book corpus yet.

### Training time

With `--block_size 256` and a batch of 32, one CPU core took about 21 seconds a step, or about 12 hours for 2,000 steps. Use a GPU if you can. On a CPU, a smaller `--block_size` helps most.

## The training text

`corpus.txt` holds 38 public-domain books from Project Gutenberg copies on GitHub (GITenberg and NLTK's sample set):

| Genre | Books |
|---|---|
| Fiction | 22 |
| Philosophy | 4 |
| Plays, history, poetry | 3 each |
| Science, essays, religious history | 1 each |

To build it again:

```bash
python "prepare corpus.py"
```

This writes `data/corpus.txt`, and a copy of each book in `data/raw/`. It removes Gutenberg's header and footer text, fixes encoding problems, drops very short files and duplicates, and removes paragraphs repeated across several books. Books are then shuffled and separated by a `<<<BOOK: Title>>>` line. Downloads that fail are skipped, so the result can differ.

To train on the new file, add `--corpus data/corpus.txt`.

## Ideas to try next

1. Raise `--dropout` or lower `--n_embd`, and watch the gap between training and validation loss.
2. Train on your own text.
3. Swap the tokenizer for a subword one such as `tiktoken`.
4. Add a KV cache to `generate.py`, which now recomputes the whole context at each step.
5. Share key and value heads between query heads (grouped-query attention).

## License

Copyright (c) Swayam Gupta. Source-available and free to use for any purpose. You may change your own copy and send pull requests, but you may not copy the code into another project or use it to build a clone. See [LICENSE](LICENSE) for the full terms.
