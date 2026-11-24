"""Harness validation (TASKS.md P0.3): run DS-1000 `reference_code` through exactly the same
extract_solution -> fit_solution_to_context -> run_ds1000_test path as model outputs.

Every correct reference must pass; any failure is a harness bug (or a broken problem), not a model error.

  python scripts/check_references.py                       # all 1000 problems
  python scripts/check_references.py --start 0 --end 150   # eval slice
  python scripts/check_references.py --ids 15 739 772
  python scripts/check_references.py --libs Scipy Sklearn

Writes eval_results/reference_check.json (full runs only, see --out), which the BENCHMARK.md
report picks up. Exit code 1 if the pass rate is below --min_rate (default 99%).
"""
import argparse
import json
import sys
import tempfile
import types
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# eval_ds1000 / ds1000_common import unsloth at module level (GPU-only, not needed here).
_stub = sys.modules.setdefault("unsloth", types.ModuleType("unsloth"))
if not hasattr(_stub, "FastLanguageModel"):
    _stub.FastLanguageModel = object

import eval_ds1000 as E  # noqa: E402
from modelquant.ds1000_common import extract_solution, fit_solution_to_context, normalize_reference  # noqa: E402
import textwrap  # noqa: E402


def normalized_reference(code: str) -> tuple[str, bool]:
    """(`inline`-style reference, converted?). Falls back to the raw reference when not inlinable."""
    norm = normalize_reference(code)
    raw = textwrap.dedent(code).strip("\n")
    return (raw, False) if norm is None else (norm, norm != raw)


def check_many(ds, indices, exec_python: Path, save_dir: Path, workers: int | None = None,
               timeout: int = 60, normalized: bool = False) -> list[dict]:
    """Run the references through the same path as model outputs, in parallel (`E.run_tests_parallel`)."""
    jobs = []
    for i in indices:
        row = ds[i]
        lib = row["metadata"]["library"]
        ref = normalized_reference(row["reference_code"])[0] if normalized else row["reference_code"]
        solution = fit_solution_to_context(extract_solution(ref), row["code_context"])
        jobs.append(dict(
            prompt_text=row["prompt"], code_context=row["code_context"], solution=solution, raw_output="",
            save_dir=save_dir, file_prefix=f"{i:04d}_{lib}_p{row['metadata']['problem_id']}",
            exec_python=exec_python, timeout=timeout,
        ))
    outs = E.run_tests_parallel(jobs, workers, progress_every=100)
    return [{"index": i, "library": ds[i]["metadata"]["library"], "passed": p, "status": st,
             "error_type": et, "exception_type": ex} for i, (p, st, et, ex) in zip(indices, outs)]


def summarize(results: list[dict]) -> dict:
    total, ok = Counter(), Counter()
    for r in results:
        total[r["library"]] += 1
        ok[r["library"]] += r["passed"]
    return {
        "passed": sum(ok.values()), "total": len(results),
        "per_library": {lib: {"passed": ok[lib], "total": total[lib]} for lib in sorted(total)},
        "failures": [r for r in results if not r["passed"]],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None, help="exclusive; default: end of dataset")
    ap.add_argument("--ids", type=int, nargs="+", help="explicit dataset indices (overrides --start/--end)")
    ap.add_argument("--libs", nargs="+", help="only these libraries (e.g. Pandas Scipy)")
    ap.add_argument("--workers", type=int, default=None, help="parallel test workers (default: CPU cores - 1; 1 = serial)")
    ap.add_argument("--normalized", action="store_true",
                    help="check the P2.7 `inline`-style references (normalize_reference) instead of the raw ones; "
                         "prints converted / kept-raw counts per library, default --out becomes reference_check_normalized.json")
    ap.add_argument("--exec_python", default=None)
    ap.add_argument("--exec_timeout", type=int, default=60)
    ap.add_argument("--min_rate", type=float, default=99.0, help="required pass rate in percent (exit 1 below)")
    ap.add_argument("--out", default=None,
                    help="JSON summary path; only written for runs over the whole dataset (empty string disables)")
    ap.add_argument("--save_dir", default=None, help="keep the generated test scripts here (default: temp dir)")
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset("xlangai/DS-1000", split="test")
    exec_python = Path(args.exec_python) if args.exec_python else E.default_exec_python()
    exec_env = E.probe_exec_env(exec_python)

    indices = args.ids if args.ids else list(range(args.start, args.end if args.end is not None else len(ds)))
    if args.libs:
        indices = [i for i in indices if ds[i]["metadata"]["library"] in args.libs]
    full_run = len(indices) == len(ds)

    save_dir = Path(args.save_dir) if args.save_dir else Path(tempfile.mkdtemp(prefix="refcheck_"))
    print(f"Checking {len(indices)} references with {exec_env['executable']} (Python {exec_env['python']}), {args.workers or E.default_workers()} workers ...")
    results = check_many(ds, indices, exec_python, save_dir, args.workers, args.exec_timeout, args.normalized)
    summ = summarize(results)
    if args.out is None:
        args.out = str(ROOT / "eval_results" / ("reference_check_normalized.json" if args.normalized else "reference_check.json"))
    norm_stats = None
    if args.normalized:
        norm_stats = {}
        for i in indices:
            d = norm_stats.setdefault(ds[i]["metadata"]["library"], {"converted": 0, "kept_raw_wrapper": 0, "unchanged": 0})
            ref, conv = normalized_reference(ds[i]["reference_code"])
            has_wrapper = "def g(" in ds[i]["reference_code"]
            d["converted" if conv else "kept_raw_wrapper" if has_wrapper else "unchanged"] += 1
        print("\nNormalization (converted / kept raw although a def g wrapper is present / unchanged):")
        for lib, d in sorted(norm_stats.items()):
            print(f"  {lib:<12} {d['converted']:>4} {d['kept_raw_wrapper']:>4} {d['unchanged']:>4}")
        summ["normalization"] = norm_stats

    print(f"\n{'Library':<12} {'Passed':>10}")
    for lib, d in summ["per_library"].items():
        print(f"{lib:<12} {d['passed']:>4}/{d['total']:<5}")
    rate = 100 * summ["passed"] / max(summ["total"], 1)
    print(f"{'TOTAL':<12} {summ['passed']:>4}/{summ['total']:<5} ({rate:.1f}%)")
    for r in summ["failures"]:
        print(f"FAIL idx={r['index']} {r['library']} [{r['error_type']}] {r['status']}")
    if summ["failures"]:
        print(f"Failing test scripts are in {save_dir}")

    if args.out and full_run:
        payload = {"date": datetime.now().strftime("%Y-%m-%d"), "rate_pct": round(rate, 2),
                   "exec_env": exec_env, "normalized": args.normalized, **summ}
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote {args.out}")
    sys.exit(0 if rate >= args.min_rate else 1)


if __name__ == "__main__":
    main()
