import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import he_flip_analysis as h


def test_undefined_names_detects_missing_import():
    assert h.undefined_names("def f(x):\n    return reduce(lambda a, b: a * b, x)") == ["reduce"]
    assert h.undefined_names("from functools import reduce\ndef f(x):\n    return reduce(max, x)") == []


def test_double_recursion():
    assert h.double_recursion("def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)")
    assert not h.double_recursion("def f(n):\n    return n if n < 2 else f(n-1)")


def test_passed_requires_base_and_plus():
    assert h.passed({"base_status": "pass", "plus_status": "pass"})
    assert not h.passed({"base_status": "pass", "plus_status": "fail"})
