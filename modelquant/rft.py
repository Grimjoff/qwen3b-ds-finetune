"""Rejection-sampling fine-tuning data (P2.4). CPU only, no model or test execution in here.

Pipeline (scripts: `rft_sample.py` GPU -> `rft_score.py` tests in `.venv-exec` -> `rft_build.py` CPU):
- samples.jsonl: one record per sampled completion {dataset_index, sample_id, raw_output, stop_reason, ...}
- scored.jsonl:  same + {solution, passed, status, error_type, duplicate_of}
- rft_train.jsonl: selected passing solutions as ChatML training texts, one per row, consumed by `train.py`
  through the `rft` data source (needs the pending patch in `scripts/patches/`).

Selection rules (each is counted in the stats so nothing is dropped silently): passed only; complete outputs only
(stop_reason != MAX_TOKENS); non-empty; no top-level `assert` (the model's invented self-tests, FINDINGS 2026-11-19);
with `target_style="inline"` also no `def g(` wrapper; whitespace-normalized dedup per problem; at most `cap` per
problem; optionally `max_rows` in total, filled round-robin over problems so coverage is kept.
"""
import json
import math
import random
import re
import textwrap
from pathlib import Path

from modelquant.ds1000_common import (TARGET_STYLES, build_ds1000_prompt, extract_solution, solution_indent,
                                      split_ds1000_prompt)

_ASSERT_RE = re.compile(r"^assert\b", re.M)
_WRAPPER_RE = re.compile(r"^def g\(", re.M)


def solution_key(solution: str) -> str:
    """Dedup key: the solution without trailing whitespace and blank lines (indentation is syntax, so kept)."""
    return "\n".join(l.rstrip() for l in solution.strip("\n").splitlines() if l.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al. 2021) from n samples with c correct."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def mark_duplicates(records: list[dict]) -> list[dict]:
    """Add `duplicate_of` in place: sample_id of the first identical solution of the same problem, else None.
    Only first occurrences are executed; empty solutions are never merged (they fail anyway)."""
    seen: dict[tuple, int] = {}
    for r in sorted(records, key=lambda r: (r["dataset_index"], r["sample_id"])):
        key = (r["dataset_index"], solution_key(r["solution"]))
        if not r["solution"].strip():
            r["duplicate_of"] = None
        elif key in seen:
            r["duplicate_of"] = seen[key]
        else:
            seen[key] = r["sample_id"]
            r["duplicate_of"] = None
    return records


def propagate_verdicts(records: list[dict]) -> list[dict]:
    """Copy the verdict of each first-occurrence sample to its duplicates (only first ones were executed)."""
    first = {(r["dataset_index"], r["sample_id"]): r for r in records if r.get("duplicate_of") is None}
    for r in records:
        if r.get("duplicate_of") is not None:
            src = first[(r["dataset_index"], r["duplicate_of"])]
            for k in ("passed", "status", "error_type", "exception_type"):
                r[k] = src.get(k)
    return records


def coverage_stats(records: list[dict], ks: tuple[int, ...] = (1, 8)) -> dict:
    """Sampling coverage on the scored set: mean sample pass rate, unbiased pass@k, per library."""
    by_problem: dict[int, list[dict]] = {}
    for r in records:
        by_problem.setdefault(r["dataset_index"], []).append(r)

    def agg(problems: list[list[dict]]) -> dict:
        out = {"problems": len(problems), "samples": sum(len(p) for p in problems)}
        if not problems:
            return out
        out["sample_pass_rate_pct"] = round(
            100 * sum(sum(bool(s["passed"]) for s in p) for p in problems) / out["samples"], 2)
        for k in ks:
            ps = [pass_at_k(len(p), sum(bool(s["passed"]) for s in p), k) for p in problems if len(p) >= k]
            out[f"pass_at_{k}_pct"] = round(100 * sum(ps) / len(ps), 2) if ps else None
        out["problems_with_pass"] = sum(any(s["passed"] for s in p) for p in problems)
        out["truncated_pct"] = round(
            100 * sum(s.get("stop_reason") == "MAX_TOKENS" for p in problems for s in p) / out["samples"], 2)
        out["unique_solution_pct"] = round(
            100 * sum(s.get("duplicate_of") is None for p in problems for s in p) / out["samples"], 2)
        return out

    libs: dict[str, list[list[dict]]] = {}
    for p in by_problem.values():
        libs.setdefault(p[0]["library"], []).append(p)
    return {"all": agg(list(by_problem.values())), "by_library": {l: agg(p) for l, p in sorted(libs.items())}}


def eligible(record: dict, target_style: str = "raw") -> str | None:
    """None if the scored sample may be a training target, else the reason it is dropped."""
    if target_style not in TARGET_STYLES:
        raise ValueError(f"target style must be one of {TARGET_STYLES}, got {target_style!r}")
    if not record.get("passed"):
        return "failed"
    if record.get("stop_reason") == "MAX_TOKENS":
        return "truncated"
    sol = record["solution"]
    if not sol.strip():
        return "empty"
    if _ASSERT_RE.search(sol):
        return "self_test_assert"
    if target_style == "inline" and _WRAPPER_RE.search(sol):
        return "def_g_wrapper"
    return None


def select_samples(records: list[dict], cap: int = 2, max_rows: int | None = None, seed: int = 42,
                   target_style: str = "raw") -> tuple[list[dict], dict]:
    """Choose training samples. Per problem: eligible, distinct solutions in a seeded random order, first `cap` kept.
    With `max_rows`: round-robin over problems (rank 0 of every problem, then rank 1, ...) until `max_rows`, so the
    cut drops second solutions before it drops any problem. Returns (selected, stats). Deterministic."""
    if cap < 1:
        raise ValueError("cap must be >= 1")
    rng = random.Random(seed)
    drops: dict[str, int] = {}
    per_problem: dict[int, list[dict]] = {}
    for r in sorted(records, key=lambda r: (r["dataset_index"], r["sample_id"])):
        why = eligible(r, target_style)
        if why is None and r.get("duplicate_of") is not None:
            why = "duplicate"
        if why:
            drops[why] = drops.get(why, 0) + 1
            continue
        per_problem.setdefault(r["dataset_index"], []).append(r)
    chosen: dict[int, list[dict]] = {}
    for idx in sorted(per_problem):
        cands = per_problem[idx][:]
        rng.shuffle(cands)
        chosen[idx] = cands[:cap]
    selected: list[dict] = []
    order = sorted(chosen)
    for rank in range(cap):
        layer = [chosen[i][rank] for i in order if len(chosen[i]) > rank]
        rng.shuffle(layer)
        for r in layer:
            if max_rows is not None and len(selected) >= max_rows:
                break
            selected.append(r)
    selected.sort(key=lambda r: (r["dataset_index"], r["sample_id"]))
    stats = {"eligible_problems": len(per_problem), "eligible_samples": sum(len(v) for v in per_problem.values()),
             "dropped": drops, "cap": cap, "max_rows": max_rows, "seed": seed, "target_style": target_style,
             "selected_rows": len(selected), "selected_problems": len({r["dataset_index"] for r in selected})}
    return selected, stats


def rft_body(solution: str, raw_prompt: str) -> str:
    """Target text in the format of `reference_body`: solution indented to its BEGIN SOLUTION slot."""
    _, context = split_ds1000_prompt(raw_prompt)
    return textwrap.indent(textwrap.dedent(solution).strip("\n"), solution_indent(context))


def rft_text(raw_prompt: str, solution: str) -> str:
    """Full ChatML training text; same shape as `build_ds1000_example` (same prompt builder)."""
    return f"{build_ds1000_prompt(raw_prompt)}{rft_body(solution, raw_prompt)}<|im_end|>"


def solution_from_output(raw_output: str) -> str:
    """The code that gets tested and trained on: `extract_solution` of the raw sample (fences/markers removed)."""
    return extract_solution(raw_output)


def write_jsonl(path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def read_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def rft_texts(path, allowed_indices) -> list[str]:
    """Training texts of an `rft_train.jsonl` for `train.py`. Leak guard: every row's dataset_index must be in
    `allowed_indices` (train fold minus the validation subset), else ValueError."""
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"RFT file {path} has no rows")
    bad = sorted({r["dataset_index"] for r in rows} - set(allowed_indices))
    if bad:
        raise ValueError(f"RFT rows outside the allowed training problems (leak?): {bad[:10]}")
    return [r["text"] for r in rows]
