"""P2.4 step 3 (CPU): build the RFT training set from scored samples.

    python scripts/rft_build.py --tag c3b-k8-s42 --cap 2 --max_rows 390 [--target_style raw|inline]

Reads `rft_data/<tag>/scored.jsonl`; writes `rft_train.jsonl` (one row per selected solution with the full ChatML
`text`) and `rft_build_stats.json` (why samples were dropped, rows/problems selected, per library).
`--max_rows 390` matches the number of DS-1000 rows of the SFT run (fold A minus validation = 390), so R4 trains
the same number of steps as R2/R3; if fewer rows are available the script says so (then raise --cap).
`--target_style` must match the Gate A style of the SFT run (`inline` also drops samples with a `def g(` wrapper).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from datasets import load_dataset  # noqa: E402
from modelquant.rft import read_jsonl, rft_text, select_samples, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cap", type=int, default=2, help="max distinct passing solutions per problem")
    ap.add_argument("--max_rows", type=int, default=390, help="total rows (0 = no limit); 390 = SFT DS-1000 row count")
    ap.add_argument("--target_style", choices=["raw", "inline"], default="raw")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = ROOT / "rft_data" / args.tag
    records = read_jsonl(out_dir / "scored.jsonl")
    selected, stats = select_samples(records, cap=args.cap, max_rows=args.max_rows or None, seed=args.seed,
                                     target_style=args.target_style)
    ds = load_dataset("xlangai/DS-1000", split="test")
    rows = [{"dataset_index": r["dataset_index"], "problem_id": r["problem_id"], "library": r["library"],
             "sample_id": r["sample_id"], "text": rft_text(ds[r["dataset_index"]]["prompt"], r["solution"])}
            for r in selected]
    write_jsonl(out_dir / "rft_train.jsonl", rows)
    stats["rows_by_library"] = dict(sorted(Counter(r["library"] for r in rows).items()))
    stats["n_problems_scored"] = len({r["dataset_index"] for r in records})
    (out_dir / "rft_build_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    if args.max_rows and len(rows) < args.max_rows:
        print(f"WARNING: only {len(rows)} rows < {args.max_rows} (SFT row count): R4 would train fewer steps. "
              f"Raise --cap (currently {args.cap}) to equalize.")
    print(f"Wrote {out_dir / 'rft_train.jsonl'}")


if __name__ == "__main__":
    main()
