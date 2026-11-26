"""Recompute `summary.spec` (and `summary.latency_subset.spec`) of spec-decode result JSONs from their `tasks`
with the current `modelquant/spec_decode.py` (CPU only), rewriting the files in place. Plain-run summaries and the
speedup are kept as stored (plain tasks are not saved in the JSON).

    python scripts/spec_resummarize.py eval_results/spec/*.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modelquant import spec_decode as sd  # noqa: E402


def resummarize(rec: dict) -> dict:
    k = rec["metadata"]["num_draft"]
    rec["summary"]["spec"] = sd.summarize(rec["tasks"], k)
    ls = rec["summary"].get("latency_subset")
    if ls:
        sub = [t for t in rec["tasks"] if t.get("in_latency_subset")]
        ls["spec"] = sd.summarize(sub, k)
    sd.validate_record(rec)
    return rec


def main(paths: list[str]) -> None:
    for p in paths:
        path = Path(p)
        rec = json.loads(path.read_text(encoding="utf-8"))
        old = rec["summary"]["spec"].get("alpha_ci95")
        resummarize(rec)
        path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        s = rec["summary"]["spec"]
        print(f"{path.name}: alpha {s['alpha']} CI {old} -> {s.get('alpha_ci95')}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
