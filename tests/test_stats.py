import pytest

from modelquant.stats import compare_runs, mcnemar_exact, paired_bootstrap_diff, protocol_key, wilson_ci


def test_wilson_known_values():
    lo, hi = wilson_ci(31, 150)  # known value: 31/150 = 20.7% -> [15.0, 27.8]
    assert (round(lo, 1), round(hi, 1)) == (15.0, 27.8)
    lo, hi = wilson_ci(24, 150)  # base 16.0% -> [11.0, 22.7]
    assert (round(lo, 1), round(hi, 1)) == (11.0, 22.7)
    assert wilson_ci(0, 0) == (0.0, 0.0)
    lo, hi = wilson_ci(0, 50)
    assert lo == 0.0 and hi > 0


def test_mcnemar_matches_recorded_result():
    assert mcnemar_exact(19, 12) == pytest.approx(0.28, abs=0.005)  # known value: p = 0.28
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 1024)


def test_bootstrap_ci_contains_diff_and_is_deterministic():
    a = [True] * 40 + [False] * 60
    b = [True] * 20 + [False] * 80
    d, lo, hi = paired_bootstrap_diff(a, b, n_boot=2000)
    assert d == pytest.approx(20.0)
    assert lo < d < hi and lo > 0
    assert paired_bootstrap_diff(a, b, n_boot=2000) == (d, lo, hi)


def _tasks(passed):
    return [{"library": "Pandas", "problem_id": i, "passed": p} for i, p in enumerate(passed)]


def test_compare_runs_counts_and_alignment():
    a = _tasks([1, 1, 0, 0, 1])
    b = list(reversed(_tasks([1, 0, 1, 0, 0])))  # order must not matter
    c = compare_runs(a, b, n_boot=500)
    assert (c["n"], c["both"], c["only_a"], c["only_b"], c["neither"]) == (5, 1, 2, 1, 1)


def _meta(**kw):
    m = {"split": {"file": "f.json", "fold": "B", "n_problems": 498}, "harness_version": "h1",
         "exec_env": {"python": "3.10.11", "libs": {"pandas": "1.5.3"}}}
    m.update(kw)
    return m


def test_protocol_key_excludes_legacy_and_separates_mismatches():
    assert protocol_key({"split_range": [0, 150]}) is None
    assert protocol_key(_meta(harness_version=None)) is None
    assert protocol_key(_meta()) == protocol_key(_meta())
    assert protocol_key(_meta()) != protocol_key(_meta(harness_version="h2"))
    assert protocol_key(_meta()) != protocol_key(_meta(split={"file": "f.json", "fold": "A", "n_problems": 502}))
    assert protocol_key(_meta()) != protocol_key(_meta(exec_env={"python": "3.10.11", "libs": {"pandas": "2.0"}}))
