"""Decontamination of generic training rows against DS-1000 (P1.7). CPU only.

A generic row (ChatML text of `processed_ml_dataset`) is a hit against a DS-1000 problem when
- its normalized word stream shares a 13-gram with the problem's prompt + reference solution, or
- one of its code lines (normalized, >= 40 chars, not an import line) equals a line of the problem's prompt/reference.
Normalization: lowercase, whitespace collapsed. `build_index` / `find_hits` are pure functions on strings so they are
unit-tested without the dataset; `ds1000_documents` pulls the real problems.
"""
import re
from collections import defaultdict

NGRAM = 13
MIN_LINE = 40
_WS = re.compile(r"\s+")
_TAG = re.compile(r"<\|im_(?:start|end)\|>(?:system|user|assistant)?")


def norm_line(line: str) -> str:
    return _WS.sub(" ", line.strip().lower())


def words(text: str) -> list[str]:
    return _TAG.sub(" ", text).lower().split()


def ngrams(text: str, n: int = NGRAM):
    w = words(text)
    for i in range(len(w) - n + 1):
        yield tuple(w[i:i + n])


def long_lines(text: str, min_len: int = MIN_LINE):
    # Import lines are skipped: `from sklearn.model_selection import train_test_split` is shared by 205/2000 generic
    # rows and says nothing about copying.
    for line in _TAG.sub("\n", text).split("\n"):
        s = norm_line(line)
        if len(s) >= min_len and not s.startswith(("import ", "from ")):
            yield s


def build_index(docs: dict[int, str], n: int = NGRAM, min_len: int = MIN_LINE) -> dict:
    """docs: DS-1000 index -> prompt + reference text. Returns lookup tables ngram/line -> set of indices."""
    gram, line = defaultdict(set), defaultdict(set)
    for idx, text in docs.items():
        for g in ngrams(text, n):
            gram[g].add(idx)
        for s in long_lines(text, min_len):
            line[s].add(idx)
    return {"n": n, "min_len": min_len, "gram": gram, "line": line}


def find_hits(text: str, index: dict) -> dict[int, set[str]]:
    """DS-1000 index -> {'ngram', 'line'} reasons for one generic row."""
    hits: dict[int, set[str]] = defaultdict(set)
    for g in ngrams(text, index["n"]):
        for i in index["gram"].get(g, ()):
            hits[i].add("ngram")
    for s in long_lines(text, index["min_len"]):
        for i in index["line"].get(s, ()):
            hits[i].add("line")
    return dict(hits)


def ds1000_documents(indices=None) -> dict[int, str]:
    from datasets import load_dataset
    ds = load_dataset("xlangai/DS-1000", split="test")
    idx = range(len(ds)) if indices is None else indices
    return {i: ds[i]["prompt"] + "\n" + ds[i]["reference_code"] for i in idx}


def fold_index(fold: str) -> dict:
    from modelquant.splits import fold_indices
    return build_index(ds1000_documents(fold_indices(fold)))


def contaminated_rows(texts: list[str], fold: str) -> list[int]:
    """Positions in `texts` that overlap any problem of `fold`."""
    index = fold_index(fold)
    return [k for k, t in enumerate(texts) if find_hits(t, index)]
