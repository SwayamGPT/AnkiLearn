"""
TOKENIZATION
============
A tokenizer turns raw text (a string) into a sequence of integers (token ids)
that a neural net can consume, and back again.

Real-world LLMs use subword tokenizers (BPE / SentencePiece) that merge
frequent character pairs into bigger chunks, giving a vocab of ~30k-100k+.
That keeps sequences short and lets the model share statistics across
similar words ("run", "running", "runner").

For a small educational model on a small corpus, a CHARACTER-level tokenizer
is best: every unique character (letters, punctuation, newline...) becomes
one token. It's trivial to implement, has zero "unknown token" problem, and
is enough to prove out every other part of the pipeline (embeddings,
attention, backprop, etc). Vocab size ends up tiny (~65 for Shakespeare).

If you later want to see BPE in action, tiktoken or Hugging Face
`tokenizers` are the standard tools -- but understand this file first.
"""

import json


class CharTokenizer:
    def __init__(self, text: str):
        # The vocabulary is just "every unique character that appears in the corpus"
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)

        # Two lookup tables: char -> id and id -> char
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    def encode(self, s: str) -> list[int]:
        """string -> list of token ids"""
        return [self.stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        """list of token ids -> string"""
        return "".join(self.itos[i] for i in ids)

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump({"stoi": self.stoi}, f)

    @classmethod
    def load(cls, path: str):
        with open(path) as f:
            data = json.load(f)
        obj = cls.__new__(cls)
        obj.stoi = data["stoi"]
        obj.itos = {int(v): k for k, v in obj.stoi.items()}
        obj.vocab_size = len(obj.stoi)
        return obj


if __name__ == "__main__":
    # quick sanity check
    text = open("corpus.txt").read()
    tok = CharTokenizer(text)
    print(f"vocab_size = {tok.vocab_size}")
    print("vocab:", "".join(tok.itos[i] for i in range(tok.vocab_size)).replace("\n", "\\n"))

    sample = "Hello, world!"
    ids = tok.encode(sample)
    print(f"'{sample}' -> {ids}")
    print(f"decoded back -> '{tok.decode(ids)}'")