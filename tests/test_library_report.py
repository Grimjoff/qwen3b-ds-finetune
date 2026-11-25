"""CPU tests for scripts/library_report.py (P2.10 analysis)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import library_report as lr  # noqa: E402


def _run(passes, wrapped=(), lib="Numpy", version="v1"):
    tasks = [{"library": lib, "problem_id": i, "passed": p,
              "raw_output": "def g(x):\n    return x" if i in wrapped else "x = 1"} for i, p in enumerate(passes)]
    tasks.append({"library": "Pandas", "problem_id": 99, "passed": True, "raw_output": ""})
    return {"metadata": {"split": {"fold": "B", "file": "f", "n_problems": 498}, "harness_version": version,
                         "exec_env": {"python": "3.10", "libs": {"numpy": "1.26.4"}}}, "tasks": tasks}


def test_summarize_and_wrapper_rate():
    s = lr.summarize(lr.library_tasks(_run([True, False, True, False], wrapped={1, 3}), "Numpy"))
    assert (s["n"], s["passed"], s["wrapper_rate"]) == (4, 2, 50.0)


def test_report_has_all_rows_and_pairs():
    base, a, b = _run([False] * 8), _run([True] * 4 + [False] * 4), _run([True] * 2 + [False] * 6, wrapped={0})
    out = lr.build_report("Numpy", ("base", base), [("in-domain", a), ("held-out", b)])
    assert out.count("\n| ") == 4 and "held-out" in out and "in-domain" in out
    assert "n" in out.splitlines()[2]


def test_mixed_protocols_refused():
    with pytest.raises(ValueError):
        lr.build_report("Numpy", ("base", _run([True])), [("x", _run([True], version="v2"))])
