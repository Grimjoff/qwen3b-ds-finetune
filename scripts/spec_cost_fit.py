"""CPU only: per-pass cost fit for speculative-decoding result JSONs (P6.2).

Least squares over the tasks of one file: total_seconds ~ a * target_passes + b * draft_passes + c.
Prints ms per target pass (a), ms per draft pass (b) and the constant c (ms, per problem). The two pass counts
are strongly collinear (draft passes ~ k * target passes), so single-file estimates are noisy.

Usage: python scripts/spec_cost_fit.py eval_results/spec/*Qwen2.5-0.5B*_subset_latest.json
"""
import json
import sys

import numpy as np


def fit_file(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        rec = json.load(f)
    tasks = [t for t in rec["tasks"] if t.get("total") is not None]
    x = np.array([[t["target_passes"], t["draft_passes"], 1.0] for t in tasks], dtype=float)
    y = np.array([t["total"] for t in tasks], dtype=float)
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    m = rec["metadata"]
    return {"file": path.replace(chr(92), "/").split("/")[-1], "target": str(m["target"]).replace(chr(92), "/").split("/")[-1],
            "k": m["num_draft"], "n": len(tasks), "ms_target_pass": coef[0] * 1000, "ms_draft_pass": coef[1] * 1000,
            "const_ms": coef[2] * 1000}


def main(paths: list[str]) -> None:
    print(f"{'target':28s} {'draft/file':44s} {'k':>2s} {'n':>3s} {'ms/target pass':>14s} {'ms/draft pass':>13s} {'const ms':>9s}")
    for p in paths:
        r = fit_file(p)
        tag = r["file"].split("__", 1)[-1].rsplit("_subset", 1)[0]
        print(f"{r['target']:28s} {tag:44s} {r['k']:>2d} {r['n']:>3d} {r['ms_target_pass']:>14.1f} {r['ms_draft_pass']:>13.1f} {r['const_ms']:>9.1f}")


if __name__ == "__main__":
    main(sys.argv[1:])
