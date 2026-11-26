"""Rebuild a run's merged 16-bit model from its adapter and fingerprint / compare it (GPU for the rebuild).

    python scripts/rebuild_merged.py <run> [--out DIR] [--verify] [--compare models/<run>] [--keep]
--verify   compare with runs/<run>/merged_sha256.json    --compare DIR  compare (sha256) with an existing merge
Exit code 1 on any mismatch. Default --out is models/_tmp_<run>, deleted afterwards unless --keep/--out is given.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modelquant import merged_cache as mc  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--out", default=None)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--compare", default=None)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    adapter = Path("adapters") / a.run
    if not adapter.exists():
        raise SystemExit(f"{adapter} not found")
    out = Path(a.out) if a.out else Path("models") / f"_tmp_{a.run}"
    mc._rm(out)
    mc.merge_adapter(adapter, out, mc.max_seq_length_for(a.run))
    fp = mc.fingerprint(out)
    print(json.dumps(fp, indent=2))
    bad = []
    if a.verify:
        sha = Path("runs") / a.run / "merged_sha256.json"
        bad += [f"vs {sha}: {d}" for d in mc.compare(fp, json.loads(sha.read_text(encoding="utf-8")))]
    if a.compare:
        bad += [f"vs {a.compare}: {d}" for d in mc.compare(fp, mc.fingerprint(a.compare))]
    if not (a.keep or a.out):
        mc._rm(out)
    print("MISMATCH:\n  " + "\n  ".join(bad) if bad else ("IDENTICAL" if (a.verify or a.compare) else "done"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
