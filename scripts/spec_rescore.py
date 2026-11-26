"""P6.1: do the lossless mismatches change pass@1? Runs the normal DS-1000 tests (same extraction, fitting and
parallel runner in `.venv-exec` as `eval_ds1000.py --rescore`) on the stored `plain_text` and `spec_text` of every
task of a spec-decode result JSON whose two texts differ, and prints/writes the comparison. CPU only.

    python scripts/spec_rescore.py eval_results/spec/<target>__<draft>_k4_mismatch_latest.json

Output: eval_results/spec/<json stem without _latest>_rescore.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modelquant import spec_decode as sd  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("--exec_python", default=None)
    ap.add_argument("--exec_timeout", type=int, default=60)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    rec = json.loads(Path(args.json).read_text(encoding="utf-8"))
    if not any("plain_text" in t for t in rec["tasks"]):
        raise SystemExit(f"{args.json} has no stored texts; rerun with --store_text (default) / --indices_from")

    from datasets import load_dataset
    import eval_ds1000 as ev  # heavy import (unsloth); reuses score_rows exactly as --rescore does
    exec_python = Path(args.exec_python) if args.exec_python else ev.default_exec_python()
    exec_env = ev.probe_exec_env(exec_python)
    exec_env["timeout_sec"] = args.exec_timeout
    print(f"Execution env: {exec_env['executable']} (Python {exec_env['python']})")

    ds = load_dataset("xlangai/DS-1000", split="test")
    rows_by_index = {t["dataset_index"]: ds[t["dataset_index"]] for t in rec["tasks"]}
    for t in rec["tasks"]:
        r = rows_by_index[t["dataset_index"]]
        if r["metadata"]["library"] != t["library"] or r["metadata"].get("problem_id") != t["problem_id"]:
            raise SystemExit(f"dataset mismatch at index {t['dataset_index']}")

    stem = Path(args.json).stem.removesuffix("_latest")
    state = {"side": "plain"}

    def score(rows, tasks):  # rescore_tasks calls this once for plain, then once for spec
        out_dir = Path("eval_outputs") / "spec_rescore" / stem / state["side"]
        ev.score_rows(rows, tasks, out_dir, exec_python, args.exec_timeout, args.workers)
        state["side"] = "spec" if state["side"] == "plain" else "plain"

    table = sd.rescore_tasks(rec["tasks"], rows_by_index, score)
    print(f"\nTasks with stored text: {table['n_tasks_with_text']} (identical text: {table['n_identical_text']})")
    print("| n mismatched | plain pass | spec pass | flipped | McNemar p |")
    print("|---|---|---|---|---|")
    print(f"| {table['n_mismatched']} | {table['plain_pass']} | {table['spec_pass']} | {table['flipped']} "
          f"| {table['mcnemar_p']:.3g} |")
    out = {"source": args.json, "target": rec["metadata"].get("target"), "draft": rec["metadata"].get("draft"),
           "harness_version": rec["metadata"].get("harness_version"), "exec_env": exec_env, **table}
    out_path = Path(args.json).parent / f"{stem}_rescore.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
