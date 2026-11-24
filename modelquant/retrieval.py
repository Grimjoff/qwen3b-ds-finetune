"""BM25 retrieval of few-shot examples (P1.6). Pure Python, no extra dependency.

Index = train-fold problems only (prompt text). For an eval problem, `retrieve` returns the top-k most similar
train rows, skipping rows that are too long (prompt + solution > MAX_CHARS, to bound prompt length) and
keeping at most one row per (library, origin) family so the shots are not near-duplicates. Everything is
fixed up front (tokenizer, k1, b, MAX_CHARS) and never tuned on fold B. Ties break by lower index, so
retrieval is deterministic.
"""
import math
import re
from collections import Counter

K1 = 1.5
B = 0.75
MAX_CHARS = 1500
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


class BM25Index:
    """Okapi BM25 (Lucene-style non-negative idf) over `docs` (list of strings)."""

    def __init__(self, docs: list[str], k1: float = K1, b: float = B):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = (sum(self.len) / len(docs)) if docs else 0.0
        df = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, query: str) -> list[float]:
        q = set(tokenize(query))
        out = []
        for tf, dl in zip(self.tf, self.len):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
            out.append(s)
        return out


class ShotRetriever:
    """Retrieve top-k train rows for a query prompt. `train_rows` are dataset rows, `train_indices` their
    dataset indices (same order); `retrieve` returns dataset indices."""

    def __init__(self, train_rows: list, train_indices: list[int], max_chars: int = MAX_CHARS):
        assert len(train_rows) == len(train_indices)
        self.rows, self.indices, self.max_chars = train_rows, list(train_indices), max_chars
        self.index = BM25Index([r["prompt"] for r in train_rows])

    def retrieve(self, query: str, k: int = 3) -> list[int]:
        sc = self.index.scores(query)
        order = sorted(range(len(sc)), key=lambda i: (-sc[i], self.indices[i]))
        chosen, fams = [], set()
        for i in order:
            r = self.rows[i]
            m = r["metadata"]
            fam = (m["library"], m["perturbation_origin_id"])
            if fam in fams or len(r["prompt"]) + len(r["reference_code"]) > self.max_chars:
                continue
            chosen.append(self.indices[i])
            fams.add(fam)
            if len(chosen) == k:
                break
        if len(chosen) < k:
            raise ValueError(f"could only retrieve {len(chosen)} shots of {k}")
        return chosen
