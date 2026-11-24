"""P1.7: overlap of the generic training data with DS-1000 (CPU only).

  python scripts/check_contamination.py            # report + write splits/contamination_generic.json

For every row of `processed_ml_dataset` (all rows, before the keyword filter, and the curated subset that R1 uses) it
reports 13-gram overlap and exact long-line (>= 40 chars) matches against each fold's prompts + reference solutions,
prints the hits with the DS-1000 index, and lists the rows `train.py` drops (overlap with the eval fold of the run).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modelquant.contamination import MIN_LINE, NGRAM, find_hits, fold_index  # noqa: E402
from modelquant.train_data import curate_generic_texts  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "splits" / "contamination_generic.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset_path", default="./processed_ml_dataset")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--show", type=int, default=15, help="max hits printed per fold")
    args = ap.parse_args()

    from datasets import load_from_disk
    rows = [r["text"] for r in load_from_disk(args.dataset_path)]
    cur_flags = [bool(curate_generic_texts([t], "none")) for t in rows]
    report = {"ngram": NGRAM, "min_line_chars": MIN_LINE, "rows_checked": len(rows),
              "rows_curated": sum(cur_flags), "folds": {}}
    hit_rows = {}
    for fold in ("A", "B"):
        index = fold_index(fold)
        hits = {k: h for k, t in enumerate(rows) if (h := find_hits(t, index))}
        hit_rows[fold] = hits
        report["folds"][fold] = {
            "rows_with_hits": len(hits),
            "rows_with_hits_curated": sum(cur_flags[k] for k in hits),
            "ngram_hits": sum(any("ngram" in r for r in h.values()) for h in hits.values()),
            "line_hits": sum(any("line" in r for r in h.values()) for h in hits.values()),
            "rows": {str(k): {str(i): sorted(r) for i, r in h.items()} for k, h in hits.items()},
        }
        print(f"\nFold {fold}: {len(hits)}/{len(rows)} generic rows overlap ({report['folds'][fold]['rows_with_hits_curated']} "
              f"of the {report['rows_curated']} curated rows)")
        for k, h in list(hits.items())[:args.show]:
            first = rows[k].split("<|im_start|>user\n", 1)[-1][:90].replace("\n", " ")
            print(f"  row {k} -> DS-1000 {sorted(h)} {sorted({x for r in h.values() for x in r})}: {first}")
    dropped_for_trainA = sorted(hit_rows["B"])
    report["train_fold_A_drops_rows"] = dropped_for_trainA
    report["train_fold_A_drops_curated"] = sum(cur_flags[k] for k in dropped_for_trainA)
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nTraining on fold A drops {len(dropped_for_trainA)} generic rows (fold-B overlap), "
          f"{report['train_fold_A_drops_curated']} of them among the {report['rows_curated']} curated rows. Wrote {args.out}")


if __name__ == "__main__":
    main()
