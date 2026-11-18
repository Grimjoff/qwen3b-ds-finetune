"""Statistics for benchmark reports (P1.2). Pure Python + numpy, no torch/unsloth, so it is testable anywhere.

- `wilson_ci`: 95% Wilson score interval for a pass rate.
- `mcnemar_exact`: two-sided exact McNemar test on the discordant pairs of two paired runs.
- `paired_bootstrap_diff`: bootstrap CI of the pass-rate difference (A - B) over problems.
- `compare_runs`: both-solved / only-A / only-B counts + the two tests above, aligned by problem.
- `protocol_key`: what two runs must share to be compared (split, harness version, exec env).
"""
from math import comb, sqrt

import numpy as np


def wilson_ci(passed: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval in percent. (0, 0) for an empty run."""
    if total <= 0:
        return 0.0, 0.0
    p = passed / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half) * 100, min(1.0, centre + half) * 100


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value: binomial test of the discordant pairs against p = 0.5."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap_diff(a: list[bool], b: list[bool], n_boot: int = 10000, seed: int = 0,
                          alpha: float = 0.05) -> tuple[float, float, float]:
    """(mean diff, lo, hi) of pass_rate(a) - pass_rate(b) in percentage points, resampling problems."""
    if len(a) != len(b):
        raise ValueError("paired runs must have the same number of problems")
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if d.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    boots = d[idx].mean(axis=1) * 100
    lo, hi = np.percentile(boots, [alpha / 2 * 100, (1 - alpha / 2) * 100])
    return float(d.mean() * 100), float(lo), float(hi)


def task_key(task: dict) -> tuple:
    """Identity of a problem across runs."""
    return task["library"], task["problem_id"]


def compare_runs(tasks_a: list[dict], tasks_b: list[dict], n_boot: int = 10000, seed: int = 0) -> dict:
    """Paired comparison of run A against run B on the problems both evaluated."""
    pa = {task_key(t): bool(t["passed"]) for t in tasks_a}
    pb = {task_key(t): bool(t["passed"]) for t in tasks_b}
    keys = sorted(set(pa) & set(pb))
    a = [pa[k] for k in keys]
    b = [pb[k] for k in keys]
    both = sum(x and y for x, y in zip(a, b))
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    diff, lo, hi = paired_bootstrap_diff(a, b, n_boot=n_boot, seed=seed)
    return {"n": len(keys), "both": both, "only_a": only_a, "only_b": only_b,
            "neither": len(keys) - both - only_a - only_b,
            "mcnemar_p": mcnemar_exact(only_a, only_b), "diff_pp": diff, "diff_lo": lo, "diff_hi": hi}


def protocol_key(meta: dict) -> tuple | None:
    """What two runs must share to be comparable: split file + fold + size, harness version and the
    execution-env library versions. None for legacy runs that lack any of these (never comparable)."""
    split, harness, env = meta.get("split"), meta.get("harness_version"), meta.get("exec_env")
    if not (isinstance(split, dict) and split.get("fold") and harness and env and env.get("libs")):
        return None
    libs = tuple(sorted((k, str(v)) for k, v in env["libs"].items()))
    return (split.get("file"), split["fold"], split.get("n_problems"), harness, env.get("python"), libs)


def describe_protocol(key: tuple) -> str:
    file, fold, n, harness, py, _ = key
    return f"{file} fold {fold} ({n} problems), harness `{harness}`, exec Python {py}"
