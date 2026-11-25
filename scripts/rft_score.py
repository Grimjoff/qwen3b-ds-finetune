"""P2.4 step 2 (CPU, tests in `.venv-exec`): score the sampled completions with the DS-1000 harness.

    python scripts/rft_score.py --tag c3b-k8-s42 [--exec_python .venv-exec\\Scripts\\python.exe] [--workers N]

Reads `rft_data/<tag>/samples.jsonl`. Each raw output goes through exactly the eval path (`extract_solution` ->
`fit_solution_to_context` -> `run_ds1000_test`, imported from `eval_ds1000`). Identical solutions of one problem are
executed once and the verdict is shared. Writes `scored.jsonl` and `coverage.json` (pass@1/pass@8 on the fold-A
training problems, per library, truncation and uniqueness rates) next to the samples. Test scripts are kept in
`rft_data/<tag>/test_scripts/`. No GPU: the unsloth import in `eval_ds1000` is stubbed (as in check_references.py).
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
_stub = sys.modules.setdefault("unsloth", types.ModuleType("unsloth"))
if not hasattr(_stub, "FastLanguageModel"):
    _stub.FastLanguageModel = object

import eval_ds1000 as E  # noqa: E402
from datasets import load_dataset  # noqa: E402
from modelquant.ds1000_common import fit_solution_to_context  # noqa: E402
from modelquant.rft import (coverage_stats, mark_duplicates, propagate_verdicts, read_jsonl,  # noqa: E402
                            solution_from_output, write_jsonl)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--exec_python", default=None, help="default: $DS1000_EXEC_PYTHON or .venv-exec")
    ap.add_argument("--exec_timeout", type=int, default=60)
    ap.add_argument("--workers", type=int, default=None, help="default: CPU cores - 1")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N unique solutions (smoke test)")
    args = ap.parse_args()

    out_dir = ROOT / "rft_data" / args.tag
    records = read_jsonl(out_dir / "samples.jsonl")
    exec_python = Path(args.exec_python) if args.exec_python else E.default_exec_python()
    exec_env = E.probe_exec_env(exec_python)
    exec_env["timeout_sec"] = args.exec_timeout
    print(f"Execution env: {exec_env['executable']} (Python {exec_env['python']}, pandas {exec_env['libs']['pandas']})")

    for r in records:
        r["solution"] = solution_from_output(r["raw_output"])
    mark_duplicates(records)
    firsts = [r for r in records if r["duplicate_of"] is None and r["solution"].strip()]
    if args.limit:
        firsts = firsts[:args.limit]
    print(f"{len(records)} samples, {sum(r['duplicate_of'] is None for r in records)} unique, executing {len(firsts)}")

    ds = load_dataset("xlangai/DS-1000", split="test")
    jobs = []
    for r in firsts:
        row = ds[r["dataset_index"]]
        jobs.append(dict(
            prompt_text=row["prompt"], code_context=row["code_context"],
            solution=fit_solution_to_context(r["solution"], row["code_context"]), raw_output=r["raw_output"],
            save_dir=out_dir / "test_scripts", file_prefix=f"{r['dataset_index']:04d}_{r['library']}_s{r['sample_id']}",
            exec_python=exec_python, timeout=args.exec_timeout))
    t0 = time.perf_counter()
    results = E.run_tests_parallel(jobs, args.workers, progress_every=100)
    print(f"Tests finished in {time.perf_counter() - t0:.0f}s")
    for r, (passed, status, error_type, exception_type) in zip(firsts, results):
        r.update(passed=passed, status=status, error_type=error_type, exception_type=exception_type)
    for r in records:           # empty solutions (and anything skipped by --limit) count as failed
        r.setdefault("passed", False)
        r.setdefault("status", "EMPTY_OR_UNSCORED")
    propagate_verdicts(records)

    write_jsonl(out_dir / "scored.jsonl", records)
    cov = coverage_stats(records)
    cov["harness_version"] = E.HARNESS_VERSION
    cov["exec_env"] = exec_env
    (out_dir / "coverage.json").write_text(json.dumps(cov, indent=2), encoding="utf-8")
    a = cov["all"]
    print(f"Coverage on {a['problems']} fold-A training problems: sample pass rate {a['sample_pass_rate_pct']}%, "
          f"pass@1 {a['pass_at_1_pct']}%, pass@8 {a['pass_at_8_pct']}% ({a['problems_with_pass']} problems with >=1 pass), "
          f"truncated {a['truncated_pct']}%, unique {a['unique_solution_pct']}%")
    print(f"Next: python scripts/rft_build.py --tag {args.tag}")


if __name__ == "__main__":
    main()
