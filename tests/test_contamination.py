"""CPU tests for the generic-data decontamination (P1.7)."""
from modelquant.contamination import NGRAM, build_index, find_hits, long_lines

DOC = "How do I merge two frames on a key column and keep every row from the left one?\nresult = left.merge(right, on='key', how='left').reset_index(drop=True)"


def _row(user, asst):
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{asst}<|im_end|>"


def test_ngram_hit_and_miss():
    idx = build_index({7: DOC})
    copied = _row("unrelated", "x = 1\n# " + " ".join(DOC.split()[:NGRAM + 2]))
    assert find_hits(copied, idx) == {7: {"ngram"}}
    assert find_hits(_row("sum two numbers", "def add(a, b):\n    return a + b"), idx) == {}


def test_ngram_needs_full_window_and_ignores_case_whitespace():
    idx = build_index({1: DOC})
    short = _row("q", " ".join(DOC.split()[:NGRAM - 1]))
    assert find_hits(short, idx) == {}
    shouty = _row("q", "   ".join(DOC.split()[:NGRAM]).upper())
    assert 1 in find_hits(shouty, idx)


def test_long_line_match_but_not_imports_or_short_lines():
    idx = build_index({3: DOC + "\nfrom sklearn.model_selection import train_test_split\ny = df.sum()"})
    hit = find_hits(_row("q", "result  =  left.merge(right, on='key', how='left').reset_index(drop=True)"), idx)
    assert hit == {3: {"line"}}
    assert find_hits(_row("q", "from sklearn.model_selection import train_test_split"), idx) == {}
    assert find_hits(_row("q", "y = df.sum()"), idx) == {}
    assert list(long_lines("import numpy as np  # a deliberately long import line to pass the limit")) == []
