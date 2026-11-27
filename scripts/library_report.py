"""Held-out-library analysis: per-library comparison of DS-1000 result JSONs on one library (default Numpy), CPU only.

  python scripts/library_report.py --library Numpy --base eval_results/Qwen2.5-Coder-3B-Instruct_latest.json ^
      --arm in-domain=eval_results/<final>_latest.json --arm held-out=eval_results/<R10>_latest.json ^
      --arm size-matched=eval_results/<R11>_latest.json

For every run: pass@1 with Wilson CI on that library's problems, the `def g(` wrapper rate in its raw outputs
(the raw-target failure mode), and a paired McNemar / bootstrap comparison against the base and against the in-domain arm.
Refuses to mix runs with different protocol keys (split / harness version / exec env). Prints markdown.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modelquant.stats import compare_runs, protocol_key, wilson_ci  # noqa: E402

WRAPPER_RE = re.compile(r"^def g\(", re.M)


def library_tasks(result: dict, library: str) -> list[dict]:
    return [t for t in result["tasks"] if t["library"] == library]


def summarize(tasks: list[dict]) -> dict:
    n = len(tasks)
    k = sum(bool(t["passed"]) for t in tasks)
    lo, hi = wilson_ci(k, n) if n else (0.0, 0.0)
    wrapped = sum(bool(WRAPPER_RE.search(t.get("raw_output") or "")) for t in tasks)
    return {"n": n, "passed": k, "pct": 100 * k / n if n else 0.0, "ci": (lo, hi),  # wilson_ci already returns percent
            "wrapper_rate": 100 * wrapped / n if n else 0.0}


def build_report(library: str, base: tuple[str, dict], arms: list[tuple[str, dict]]) -> str:
    runs = [base] + arms
    keys = {protocol_key(r["metadata"]) for _, r in runs}
    if len(keys) != 1 or None in keys:
        raise ValueError(f"runs have missing or different protocol keys (legacy run or mixed harness/split/env), not comparable: {keys}")
    tasks = {name: library_tasks(r, library) for name, r in runs}
    if not tasks[base[0]]:
        raise ValueError(f"no {library} tasks in {base[0]}")
    lines = [f"### {library} (fold B), paired on identical problems", "",
             "| run | n | pass@1 | 95% CI | wrapper rate | vs base (McNemar p, diff pp) | vs in-domain |", "|---|---|---|---|---|---|---|"]
    ref = arms[0][0] if arms else None
    for name, _ in runs:
        s = summarize(tasks[name])
        vb = vi = "-"
        if name != base[0]:
            c = compare_runs(tasks[name], tasks[base[0]])
            vb = f"p={c['mcnemar_p']:.3f}, {c['diff_pp']:+.1f} [{c['diff_lo']:+.1f}, {c['diff_hi']:+.1f}] ({c['only_a']}/{c['only_b']})"
            if name != ref:
                c = compare_runs(tasks[name], tasks[ref])
                vi = f"p={c['mcnemar_p']:.3f}, {c['diff_pp']:+.1f} [{c['diff_lo']:+.1f}, {c['diff_hi']:+.1f}] ({c['only_a']}/{c['only_b']})"
        lines.append(f"| {name} | {s['n']} | {s['pct']:.1f}% ({s['passed']}) | [{s['ci'][0]:.1f}, {s['ci'][1]:.1f}] | "
                     f"{s['wrapper_rate']:.1f}% | {vb} | {vi} |")
    lines += ["", "(a/b) = problems solved only by the row / only by the comparison run. The first `--arm` is the in-domain reference."]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", default="Numpy")
    ap.add_argument("--base", required=True, help="result JSON of the untuned base model")
    ap.add_argument("--arm", action="append", required=True, metavar="NAME=JSON", help="repeat; first one is the in-domain arm")
    a = ap.parse_args(argv)
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))  # noqa: E731
    arms = []
    for spec in a.arm:
        name, _, path = spec.partition("=")
        arms.append((name, load(path)))
    print(build_report(a.library, ("base", load(a.base)), arms))
    return 0


if __name__ == "__main__":
    sys.exit(main())
