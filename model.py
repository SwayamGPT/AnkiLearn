"""
THE MODEL
=========
A GPT-style decoder-only Transformer. Reading order for learning:
  1. EMBEDDINGS      - turn token ids into vectors the model can compute with
  2. CAUSAL ATTENTION - let each position look at (a weighted mix of) earlier positions
  3. MLP             - per-position non-linear transform
  4. BLOCK           - attention + MLP, wrapped with residual connections & layernorm
  5. GPT             - stack of blocks + final projection back to vocab logits
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 256    # max context length (sequence length) the model can attend over
    n_layer: int = 6         # number of transformer blocks stacked
    n_head: int = 6          # number of attention heads per block
    n_embd: int = 384        # embedding / hidden dimension
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    """
    ATTENTION, the core mechanism of a Transformer.

    Intuition: for every position (token) in the sequence, attention produces
    a NEW vector that is a weighted average of the value-vectors of every
    OTHER position, where the weights ("attention scores") are computed by
    comparing that position's "query" against every position's "key".

        query  = "what am I looking for?"
        key    = "what do I contain?"
        value  = "what do I actually offer if you attend to me?"

    score(i, j) = query_i . key_j / sqrt(head_dim)     <- scaled dot product
    weights     = softmax(scores over j)                <- turns scores into a
                                                            probability distribution
    output_i    = sum_j weights(i, j) * value_j          <- weighted mix of values

    CAUSAL MASKING: this is a language model that predicts the NEXT token, so
    position i must never be allowed to see positions j > i (the future) --
    that would let it "cheat" during training since the answer is right there
    in the input. We enforce this by setting score(i, j) = -infinity for all
    j > i BEFORE the softmax, so after softmax those positions get weight 0.

    Multi-head: instead of one big attention computation, we split n_embd into
    n_head smaller chunks and run attention independently in each ("heads"),
    then concatenate the results. This lets different heads specialize in
    different kinds of relationships (e.g. one head tracks subject-verb
    agreement, another tracks nearby punctuation, etc).
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head

        # One linear layer that projects the input into Q, K, V all at once (efficiency trick)
        self.qkv_proj = nn.Linear(config.n_embd, 3 * config.n_embd)
        # Output projection applied after heads are concatenated back together
        self.out_proj = nn.Linear(config.n_embd, config.n_embd)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # The causal mask: a lower-triangular matrix of 1s. Registered as a buffer
        # (not a parameter) so it moves with .to(device) but isn't trained.
        mask = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer("causal_mask", mask.view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.shape  # batch, sequence length (time), embedding dim

        qkv = self.qkv_proj(x)                       # (B, T, 3C)
        q, k, v = qkv.split(C, dim=2)                 # each (B, T, C)

        # reshape C -> (n_head, head_dim) and move head dim next to batch so
        # each head is computed independently and in parallel
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hd)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # scaled dot-product attention scores: (B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # CAUSAL MASK: forbid attending to future positions
        att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))

        att = F.softmax(att, dim=-1)   # turn scores into a probability distribution per row
        att = self.attn_dropout(att)

        out = att @ v                                  # (B, nh, T, hd) weighted sum of values
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # merge heads back -> (B, T, C)

        out = self.resid_dropout(self.out_proj(out))
        return out


class MLP(nn.Module):
    """
    Position-wise feed-forward network. Applied independently to every
    position (no mixing across positions -- that's attention's job).
    Standard design: expand to 4x, apply GELU non-linearity, project back down.
    This is where a lot of the model's "knowledge" ends up being stored.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.fc2(self.gelu(self.fc1(x))))


class Block(nn.Module):
    """
    One Transformer block = attention + MLP, each wrapped in a residual
    ("skip") connection and preceded by LayerNorm (this ordering is called
    "pre-norm" and is what makes deep transformers train stably).

    Residual connections (x = x + sublayer(x)) matter a lot for backprop:
    they give gradients a direct path back to earlier layers, avoiding the
    vanishing-gradient problem that plagued deep nets before this trick.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    """
    EMBEDDINGS
    ----------
    A token id is just an index -- it has no notion of meaning or similarity
    on its own. The embedding table (vocab_size x n_embd) is a learned lookup:
    token id -> dense vector. Similar tokens can end up with similar vectors
    purely because gradient descent pushes them there to reduce loss.

    Attention has no built-in sense of ORDER (it's a set operation over
    positions), so we add a second embedding, the POSITIONAL embedding
    (block_size x n_embd), one learned vector per position 0..T-1, and add it
    to the token embedding. Now the same token gets a slightly different
    vector depending on where it sits in the sequence.

        x = token_embedding(id) + position_embedding(pos)
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)

        # Final projection: hidden vector -> a score ("logit") for every vocab entry
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: share the token embedding matrix with the output projection.
        # Standard trick -- saves vocab_size * n_embd parameters and tends to help quality.
        self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        """
        idx:     (B, T) token ids
        targets: (B, T) token ids shifted by 1 (the "next token" to predict), or None
        """
        B, T = idx.shape
        assert T <= self.config.block_size, "sequence longer than block_size"

        pos = torch.arange(0, T, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(pos)   # (B, T, n_embd)
        x = self.drop(x)

        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)

        logits = self.lm_head(x)  # (B, T, vocab_size) -- unnormalized scores per next-token

        loss = None
        if targets is not None:
            # LOSS: cross-entropy between predicted next-token distribution and
            # the actual next token. Flatten batch & time dims into one axis.
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Autoregressive sampling: repeatedly predict the next token and append it."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature  # only need the last position's logits

            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx


if __name__ == "__main__":
    # sanity check + parameter count for a few configs
    for n_layer, n_head, n_embd in [(6, 6, 384), (8, 8, 512)]:
        cfg = GPTConfig(vocab_size=65, block_size=256, n_layer=n_layer, n_head=n_head, n_embd=n_embd)
        m = GPT(cfg)
        n = m.num_params()
        print(f"n_layer={n_layer} n_head={n_head} n_embd={n_embd} -> {n/1e6:.2f}M params")

        x = torch.randint(0, 65, (2, 16))
        y = torch.randint(0, 65, (2, 16))
        logits, loss = m(x, y)
        print("logits shape:", logits.shape, "loss:", loss.item())