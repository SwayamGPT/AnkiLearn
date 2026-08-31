"""
CORPUS PREPARATION
===================
Builds data/corpus.txt from real public-domain books instead of a tiny
synthetic file, so the model has an actual varied distribution to learn.

Two sources, both reachable without hitting gutenberg.org directly:

1. GITenberg (https://github.com/GITenberg) -- a project that mirrors
   individual Project Gutenberg books as their own GitHub repos, one book
   per repo, plain UTF-8 text with the standard Gutenberg header/footer
   still attached (we strip it below). Fetched via raw.githubusercontent.com.

2. The `gutenberg` sample bundled with NLTK's data repo -- 18 books that
   were already boilerplate-stripped by the NLTK maintainers. Good filler
   for genres (poetry, plays, religious/historical text) that didn't have
   a working GITenberg mirror at the URLs we guessed.

Both are on GitHub infrastructure, which keeps this script runnable in
network-restricted sandboxes. If you have unrestricted internet on your own
machine, feel free to point SOURCES at gutenberg.org or standardebooks.org
directly instead -- the cleaning logic below doesn't care where the text
came from.

NOTE ON COPYRIGHT: these are U.S. public-domain texts per Project Gutenberg's
own designation. Public-domain status can differ by jurisdiction -- check
before redistributing a model or dataset built from these internationally.

Pipeline:
    download -> strip Gutenberg boilerplate -> normalize whitespace
    -> drop too-short docs -> cross-document paragraph dedup (kills repeated
    license text / transcriber's notes) -> shuffle document order
    -> concatenate with clear boundaries -> data/corpus.txt
"""

import hashlib
import os
import re
import zipfile
import random
import urllib.request
from collections import Counter
from dataclasses import dataclass

RAW_DIR = "data/raw"
OUT_PATH = "data/corpus.txt"
MIN_DOC_CHARS = 2000          # drop anything shorter than this after cleaning
BOILERPLATE_DOC_THRESHOLD = 3  # a paragraph repeated in >= this many docs is boilerplate
SEED = 1337

GITENBERG_BASE = "https://raw.githubusercontent.com/GITenberg/{repo}/master/{gid}.txt"
NLTK_GUTENBERG_ZIP = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip"


@dataclass
class Source:
    title: str
    genre: str
    repo: str = None   # GITenberg repo slug
    gid: str = None     # Gutenberg id / filename stem


# Hand-curated, verified-reachable (as of this run) GITenberg mirrors,
# roughly targeting: 40% fiction, 20% history/biography, 15% science/tech,
# 10% philosophy, 10% essays/politics, 5% poetry/plays (the last filled in
# by the NLTK bundle below, since our GITenberg poetry/play guesses 404'd).
SOURCES = [
    # --- fiction ---
    Source("Pride and Prejudice", "fiction", "Pride-and-Prejudice_1342", "1342"),
    Source("Adventures of Huckleberry Finn", "fiction", "Adventures-of-Huckleberry-Finn_76", "76"),
    Source("Dracula", "fiction", "Dracula_345", "345"),
    Source("The Adventures of Sherlock Holmes", "fiction", "The-Adventures-of-Sherlock-Holmes_1661", "1661"),
    Source("Great Expectations", "fiction", "Great-Expectations_1400", "1400"),
    Source("Wuthering Heights", "fiction", "Wuthering-Heights_768", "768"),
    Source("The Picture of Dorian Gray", "fiction", "The-Picture-of-Dorian-Gray_174", "174"),
    Source("Twenty Thousand Leagues Under the Sea", "fiction", "Twenty-Thousand-Leagues-under-the-Sea_164", "164"),
    Source("The War of the Worlds", "fiction", "The-War-of-the-Worlds_36", "36"),
    Source("The Time Machine", "fiction", "The-Time-Machine_35", "35"),
    Source("A Tale of Two Cities", "fiction", "A-Tale-of-Two-Cities_98", "98"),
    # --- history / biography ---
    Source("The Federalist Papers", "history", "The-Federalist-Papers_1404", "1404"),
    Source("Autobiography of Benjamin Franklin", "history", "Autobiography-of-Benjamin-Franklin_20203", "20203"),
    Source("The Art of War", "history", "The-Art-of-War_132", "132"),
    # --- science / tech ---
    Source("Relativity: The Special and General Theory", "science", "Relativity-The-Special-and-General-Theory_5001", "5001"),
    # --- philosophy ---
    Source("Meditations", "philosophy", "Meditations_2680", "2680"),
    Source("The Republic", "philosophy", "The-Republic_1497", "1497"),
    Source("Beyond Good and Evil", "philosophy", "Beyond-Good-and-Evil_4363", "4363"),
    Source("The Prince", "philosophy", "The-Prince_1232", "1232"),
    # --- essays / political journalism-adjacent ---
    Source("Common Sense", "essays", "Common-Sense_147", "147"),
]

# genre labels for the NLTK bundle (already boilerplate-free)
NLTK_GENRE = {
    "austen-emma.txt": "fiction",
    "austen-persuasion.txt": "fiction",
    "austen-sense.txt": "fiction",
    "carroll-alice.txt": "fiction",
    "chesterton-ball.txt": "fiction",
    "chesterton-brown.txt": "fiction",
    "chesterton-thursday.txt": "fiction",
    "edgeworth-parents.txt": "fiction",
    "melville-moby_dick.txt": "fiction",
    "bryant-stories.txt": "fiction",
    "burgess-busterbrown.txt": "fiction",
    "bible-kjv.txt": "religious_history",
    "blake-poems.txt": "poetry",
    "milton-paradise.txt": "poetry",
    "whitman-leaves.txt": "poetry",
    "shakespeare-caesar.txt": "plays",
    "shakespeare-hamlet.txt": "plays",
    "shakespeare-macbeth.txt": "plays",
}

# --- Gutenberg boilerplate markers (both old- and new-style) ---
START_RE = re.compile(
    r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE | re.DOTALL,
)
END_RE = re.compile(
    r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*",
    re.IGNORECASE | re.DOTALL,
)
OLD_START_RE = re.compile(r"\*END\*THE SMALL PRINT.*?\n", re.IGNORECASE | re.DOTALL)


def strip_gutenberg_boilerplate(text: str) -> str:
    """Cut everything before the START marker and after the END marker."""
    m = START_RE.search(text)
    if m:
        text = text[m.end():]
    else:
        m2 = OLD_START_RE.search(text)
        if m2:
            text = text[m2.end():]
    m = END_RE.search(text)
    if m:
        text = text[:m.start()]
    return text


TRAILING_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*End of (the )?Project Gutenberg.*$", re.IGNORECASE | re.MULTILINE
)


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x1a", "")  # trailing SUB/EOF byte some Gutenberg files end with
    # drop other non-printable control chars (keep \n and \t)
    text = "".join(c for c in text if c == "\n" or c == "\t" or c >= " " or c == "")
    text = TRAILING_BOILERPLATE_LINE_RE.sub("", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))   # trailing spaces per line
    text = re.sub(r"\n{3,}", "\n\n", text)                          # collapse 3+ blank lines to 1
    return text.strip()


def decode_best_effort(raw: bytes) -> str:
    """Avoid U+FFFD mojibake from blind utf-8-with-replace decoding."""
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def download(url: str, timeout: int = 30) -> bytes | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "corpus-prep/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except Exception as e:
        print(f"  [skip] {url} -> {e}")
        return None


def fetch_gitenberg_sources():
    docs = []  # list of (title, genre, cleaned_text)
    for s in SOURCES:
        url = GITENBERG_BASE.format(repo=s.repo, gid=s.gid)
        print(f"downloading: {s.title} ({s.genre})")
        raw = download(url)
        if raw is None:
            continue
        text = decode_best_effort(raw)
        text = strip_gutenberg_boilerplate(text)
        text = normalize_whitespace(text)
        docs.append((s.title, s.genre, text))
    return docs


def fetch_nltk_bundle():
    print("downloading: NLTK gutenberg sample bundle")
    raw = download(NLTK_GUTENBERG_ZIP)
    docs = []
    if raw is None:
        return docs
    tmp_zip = "/tmp/_nltk_gutenberg.zip"
    with open(tmp_zip, "wb") as f:
        f.write(raw)
    with zipfile.ZipFile(tmp_zip) as zf:
        for name in zf.namelist():
            base = os.path.basename(name)
            if base not in NLTK_GENRE:
                continue
            text = decode_best_effort(zf.read(name))
            text = strip_gutenberg_boilerplate(text)  # some NLTK bundle files still carry it
            text = normalize_whitespace(text)
            title = base.replace(".txt", "").replace("-", " ").title()
            docs.append((title, NLTK_GENRE[base], text))
    return docs


def dedup_paragraphs(docs):
    """
    Cross-document paragraph-level dedup: a paragraph that appears near-
    identically in several different books is almost certainly boilerplate
    (license text, transcriber's notes, page-number artifacts) rather than
    genuine content, so we drop it wherever it occurs.
    """
    def norm_hash(p):
        return hashlib.md5(re.sub(r"\s+", " ", p.strip().lower()).encode()).hexdigest()

    counts = Counter()
    doc_paragraphs = []
    for title, genre, text in docs:
        paras = text.split("\n\n")
        doc_paragraphs.append(paras)
        for p in paras:
            if len(p.strip()) > 40:  # only count substantial paragraphs
                counts[norm_hash(p)] += 1

    cleaned_docs = []
    for (title, genre, _), paras in zip(docs, doc_paragraphs):
        kept = [p for p in paras if counts[norm_hash(p)] < BOILERPLATE_DOC_THRESHOLD or len(p.strip()) <= 40]
        cleaned_docs.append((title, genre, "\n\n".join(kept).strip()))
    return cleaned_docs


def main():
    random.seed(SEED)
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    docs = fetch_gitenberg_sources() + fetch_nltk_bundle()

    # exact full-document dedup (defensive, in case a title got fetched twice)
    seen_hashes = set()
    unique_docs = []
    for title, genre, text in docs:
        h = hashlib.md5(text.encode()).hexdigest()
        if h in seen_hashes:
            print(f"  [dup] dropping duplicate: {title}")
            continue
        seen_hashes.add(h)
        unique_docs.append((title, genre, text))

    # drop too-short docs (failed downloads, stubs, etc.)
    unique_docs = [(t, g, x) for (t, g, x) in unique_docs if len(x) >= MIN_DOC_CHARS]

    # cross-document boilerplate paragraph removal
    unique_docs = dedup_paragraphs(unique_docs)
    unique_docs = [(t, g, x) for (t, g, x) in unique_docs if len(x) >= MIN_DOC_CHARS]

    # write cleaned per-book files for inspection
    for title, genre, text in unique_docs:
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        with open(os.path.join(RAW_DIR, f"{genre}__{slug}.txt"), "w") as f:
            f.write(text)

    # shuffle DOCUMENT order (keeps each book's internal chapter order intact)
    # so genres are interleaved through the corpus rather than blocked together
    random.shuffle(unique_docs)

    # concatenate with a clear, distinctive boundary marker between books
    parts = []
    genre_counts = Counter()
    total_chars = 0
    for title, genre, text in unique_docs:
        parts.append(f"\n\n<<<BOOK: {title}>>>\n\n{text}")
        genre_counts[genre] += 1
        total_chars += len(text)

    corpus = "".join(parts).strip() + "\n"
    with open(OUT_PATH, "w") as f:
        f.write(corpus)

    print("\n--- corpus summary ---")
    print(f"documents kept: {len(unique_docs)}")
    for g, c in genre_counts.most_common():
        print(f"  {g:20s} {c}")
    print(f"total size: {len(corpus)/1e6:.2f} MB ({len(corpus):,} chars)")
    print(f"wrote {OUT_PATH}")
    print(f"per-book cleaned text also saved under {RAW_DIR}/ for inspection")


if __name__ == "__main__":
    main()