"""P2.4: RFT selection / dedup / data-building logic on tiny synthetic inputs (CPU, no model, no test execution)."""
from pathlib import Path

import pytest
import yaml

from modelquant.ds1000_common import build_ds1000_example
from modelquant import rft

ROOT = Path(__file__).resolve().parent.parent

PROMPT = "Problem text.\nA:\n<code>\nimport pandas as pd\ndf = pd.DataFrame()\n</code>\nBEGIN SOLUTION\n<code>\n"
FUNC_PROMPT = "Problem.\nA:\n<code>\ndef f(x):\n    # BEGIN SOLUTION\n    [insert]\n    # END SOLUTION\n</code>\n"


def rec(idx, sid, sol, passed=True, stop="EOS_TOKEN", lib="Pandas", dup=None):
    return {"dataset_index": idx, "sample_id": sid, "problem_id": idx, "library": lib, "solution": sol,
            "passed": passed, "stop_reason": stop, "duplicate_of": dup, "raw_output": sol}


def test_solution_key_ignores_trailing_whitespace_and_blank_lines():
    assert rft.solution_key("x = 1  \n\n\ny = 2\n") == rft.solution_key("x = 1\ny = 2")
    assert rft.solution_key("if a:\n    b") != rft.solution_key("if a:\nb")   # indentation is syntax


def test_mark_duplicates_per_problem_only():
    recs = [rec(1, 0, "a = 1"), rec(1, 1, "a = 1  "), rec(1, 2, "a = 2"), rec(2, 0, "a = 1"), rec(2, 1, "")]
    rft.mark_duplicates(recs)
    assert [r["duplicate_of"] for r in recs] == [None, 0, None, None, None]   # problem 2's `a = 1` is not a dup of problem 1's


def test_propagate_verdicts_copies_from_first():
    recs = [rec(1, 0, "a", passed=True), rec(1, 1, "a", passed=False, dup=0)]
    rft.propagate_verdicts(recs)
    assert recs[1]["passed"] is True


def test_pass_at_k():
    assert rft.pass_at_k(8, 0, 8) == 0.0
    assert rft.pass_at_k(8, 1, 8) == 1.0
    assert rft.pass_at_k(8, 4, 1) == pytest.approx(0.5)
    assert rft.pass_at_k(2, 1, 2) == 1.0


def test_coverage_stats():
    recs = ([rec(1, i, f"s{i}", passed=i < 2) for i in range(4)]
            + [rec(2, i, "same", passed=False, lib="Numpy", dup=0 if i else None) for i in range(4)])
    cov = rft.coverage_stats(recs, ks=(1, 4))
    a = cov["all"]
    assert a["problems"] == 2 and a["samples"] == 8 and a["problems_with_pass"] == 1
    assert a["sample_pass_rate_pct"] == 25.0 and a["pass_at_4_pct"] == 50.0 and a["pass_at_1_pct"] == 25.0
    assert a["unique_solution_pct"] == 62.5
    assert set(cov["by_library"]) == {"Numpy", "Pandas"}


@pytest.mark.parametrize("kw,why", [
    (dict(passed=False), "failed"),
    (dict(stop="MAX_TOKENS"), "truncated"),
    (dict(sol="  \n"), "empty"),
    (dict(sol="result = 1\nassert result == 2"), "self_test_assert"),
])
def test_eligible_drops(kw, why):
    r = rec(1, 0, kw.get("sol", "result = 1"), passed=kw.get("passed", True), stop=kw.get("stop", "EOS_TOKEN"))
    assert rft.eligible(r) == why


def test_eligible_wrapper_only_dropped_for_inline():
    r = rec(1, 0, "def g(df):\n    return df\nresult = g(df.copy())")
    assert rft.eligible(r, "raw") is None
    assert rft.eligible(r, "inline") == "def_g_wrapper"
    assert rft.eligible(rec(1, 0, "x = 1  # assert is fine in comments or names"), "raw") is None
    assert rft.eligible(rec(1, 0, "assertion_count = 1")) is None   # `assert\b` must not match identifiers
    with pytest.raises(ValueError):
        rft.eligible(r, "bogus")


def _pool():
    recs = []
    for idx in range(10, 15):                       # 5 problems x 4 distinct passing samples
        recs += [rec(idx, s, f"r = {idx} + {s}") for s in range(4)]
    recs += [rec(20, 0, "bad", passed=False), rec(21, 0, "dup", dup=None), rec(21, 1, "dup", dup=0)]
    return recs


def test_select_caps_per_problem_and_is_deterministic():
    a, st = rft.select_samples(_pool(), cap=2, seed=1)
    b, _ = rft.select_samples(_pool(), cap=2, seed=1)
    c, _ = rft.select_samples(_pool(), cap=2, seed=2)
    assert [(r["dataset_index"], r["sample_id"]) for r in a] == [(r["dataset_index"], r["sample_id"]) for r in b]
    assert len(c) == len(a)
    per = {}
    for r in a:
        per[r["dataset_index"]] = per.get(r["dataset_index"], 0) + 1
    assert all(n <= 2 for n in per.values()) and per[21] == 1            # duplicate of 21 dropped, 21 kept once
    assert 20 not in per                                                 # failed-only problem has no row
    assert st["dropped"] == {"failed": 1, "duplicate": 1}
    assert st["selected_rows"] == len(a) == 11 and st["selected_problems"] == 6


def test_select_max_rows_keeps_coverage_first():
    sel, st = rft.select_samples(_pool(), cap=3, max_rows=6, seed=0)
    assert st["selected_rows"] == 6 and len({r["dataset_index"] for r in sel}) == 6   # one per problem before any second
    sel, _ = rft.select_samples(_pool(), cap=3, max_rows=8, seed=0)
    assert len(sel) == 8 and len({r["dataset_index"] for r in sel}) == 6


def test_select_never_picks_ineligible_even_with_big_cap():
    sel, _ = rft.select_samples(_pool(), cap=50, seed=0)
    assert all(r["passed"] and r["duplicate_of"] is None for r in sel) and len(sel) == 5 * 4 + 1


def test_select_cap_validation():
    with pytest.raises(ValueError):
        rft.select_samples([], cap=0)


def test_rft_text_matches_reference_format():
    """Same prompt builder and indentation as `build_ds1000_example`: a sample equal to the reference is byte-identical."""
    for prompt, ref in ((PROMPT, "result = df.copy()\nresult['a'] = 1"), (FUNC_PROMPT, "y = x + 1\nreturn y")):
        row = {"prompt": prompt, "reference_code": ref}
        assert rft.rft_text(prompt, ref) == build_ds1000_example(row)
    assert rft.rft_text(FUNC_PROMPT, "y = x\nreturn y").endswith("    y = x\n    return y<|im_end|>")


def test_solution_from_output_strips_fences_and_markers():
    out = "```python\nresult = 1\n```\nSome chatter"
    assert rft.solution_from_output(out) == "result = 1"


def test_rft_texts_leak_guard_and_roundtrip(tmp_path):
    p = tmp_path / "rft_train.jsonl"
    rft.write_jsonl(p, [{"dataset_index": 3, "text": "t3"}, {"dataset_index": 5, "text": "t5"}])
    assert rft.rft_texts(p, [3, 5, 7]) == ["t3", "t5"]
    with pytest.raises(ValueError, match="leak"):
        rft.rft_texts(p, [3])
    rft.write_jsonl(p, [])
    with pytest.raises(ValueError, match="no rows"):
        rft.rft_texts(p, [3])


def test_real_split_excludes_validation_and_fold_b():
    """The sampling set is the SFT training set: fold A minus validation, never fold B."""
    from modelquant.splits import fold_indices, load_validation, train_indices
    idx = set(train_indices("A", with_validation=True))
    assert not idx & set(load_validation()) and not idx & set(fold_indices("B")) and len(idx) == 390


def test_staged_r4_configs_match_sft_configs():
    """Staged R4 configs (scripts/patches/rft-configs) differ from the matching SFT config only in name and data source."""
    for k in ("q3b", "c3b"):
        r4 = yaml.safe_load((ROOT / "scripts" / "patches" / "rft-configs" / f"rft-mix-{k}-s42.yaml").read_text(encoding="utf-8"))
        sft = yaml.safe_load((ROOT / "configs" / f"sft-mix-raw-{k}-s42.yaml").read_text(encoding="utf-8"))
        assert r4["run_name"] == f"rft-mix-{k}-s42" and r4["base_model"] == sft["base_model"] and r4["seed"] == sft["seed"]
        assert r4["data"]["sources"] == ["rft", "generic_curated"] and r4["data"]["rft_path"].endswith("rft_train.jsonl")
        d4 = {k2: v for k2, v in r4["data"].items() if k2 not in ("sources", "rft_path")}
        ds = {k2: v for k2, v in sft["data"].items() if k2 != "sources"}
        assert {**ds, "target_style": "raw"} == d4          # same fold/system prompt/validation
        assert set(r4) - {"run_name", "data"} == set(sft) - {"run_name", "data"}


def test_patch_file_present():
    assert "SOURCES" in (ROOT / "scripts" / "patches" / "p2.4-rft-source.patch").read_text(encoding="utf-8")
