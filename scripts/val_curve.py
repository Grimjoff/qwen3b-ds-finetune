"""P2.8: validation curve of a training run (pass@1 + avg tokens + eval loss per epoch).

    # GPU, sequential (one eval_ds1000 run per epoch adapter; add --with_base for the epoch-0 point):
    python scripts/val_curve.py sft-mix-raw-q3b-s42 --eval --with_base
    # CPU only: collect the finished eval_results/val/*.json + runs/<name>/loss_log.json, write the table/plot:
    python scripts/val_curve.py sft-mix-raw-q3b-s42

Epoch adapters come from `train.py` with `data.validation: true`: `adapters/<run>/checkpoint-<step>` (one per
epoch). Outputs: `runs/<run>/val_curve.json`, `val_curve.md`, and `val_curve.png` if matplotlib is installed.
Paired comparisons between epochs are possible because every point is on the same ~112 frozen problems.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modelquant.stats import wilson_ci  # noqa: E402

BASE_MODEL = "unsloth/Qwen2.5-3B-Instruct"


def epoch_checkpoints(adapter_dir: Path) -> list[Path]:
    """`checkpoint-<step>` dirs sorted by step; the k-th one is the end of epoch k (save_strategy='epoch')."""
    found = [(int(m.group(1)), p) for p in adapter_dir.glob("checkpoint-*") if (m := re.fullmatch(r"checkpoint-(\d+)", p.name))]
    return [p for _, p in sorted(found)]


def eval_loss_points(loss_log: list[dict]) -> list[dict]:
    return [{"epoch": e["epoch"], "step": e.get("step"), "eval_loss": e["eval_loss"]} for e in loss_log if "eval_loss" in e]


def collect(run: str, val_dir: Path, loss_log: list[dict], n_epochs_hint: int | None = None) -> dict:
    """Join per-epoch result JSONs (tags `<run>-ep<k>`, k=0 is the base model) with the eval-loss log."""
    points = []
    for p in sorted(val_dir.glob(f"{run}-ep*_latest.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        k = int(re.search(r"-ep(\d+)_latest", p.name).group(1))
        s = data["summary"]
        lo, hi = wilson_ci(s["passed_count"], s["total_count"])
        points.append({"epoch": k, "passed": s["passed_count"], "total": s["total_count"],
                       "pass_at_1_pct": s["pass_at_1_pct"], "ci_lo_pct": round(lo, 1), "ci_hi_pct": round(hi, 1),
                       "avg_generated_tokens": s["avg_generated_tokens"],
                       "natural_stop_rate_pct": s.get("natural_stop_rate_pct"),
                       "passed_problems": data["passed_problems"], "harness_version": data["metadata"].get("harness_version")})
    points.sort(key=lambda r: r["epoch"])
    return {"run": run, "val_pass": points, "eval_loss": eval_loss_points(loss_log)}


def verdict(curve: dict) -> str:
    """Plain-language under/over-training read of the curve (a hint for the Log, not a significance test)."""
    pts = [p for p in curve["val_pass"] if p["epoch"] > 0]
    if len(pts) < 2:
        return "not enough epochs evaluated"
    best = max(pts, key=lambda p: p["pass_at_1_pct"])
    last = pts[-1]
    se = (last["pass_at_1_pct"] * (100 - last["pass_at_1_pct"]) / last["total"]) ** 0.5
    msg = f"best epoch {best['epoch']} ({best['pass_at_1_pct']}%), last epoch {last['epoch']} ({last['pass_at_1_pct']}%), SE about {se:.1f}pp"
    el = curve["eval_loss"]
    if len(el) >= 2 and el[-1]["eval_loss"] > min(e["eval_loss"] for e in el) + 1e-3:
        msg += "; eval loss rises after its minimum (overfitting signal)"
    if best["epoch"] == last["epoch"] and last["pass_at_1_pct"] > pts[-2]["pass_at_1_pct"] + se:
        msg += "; still rising at the last epoch (maybe under-trained)"
    elif best["epoch"] < last["epoch"] and best["pass_at_1_pct"] > last["pass_at_1_pct"] + se:
        msg += "; peak before the last epoch (maybe over-trained)"
    else:
        msg += "; differences within noise: keep the epoch count"
    return msg


def write_outputs(curve: dict, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    curve["verdict"] = verdict(curve)
    (run_dir / "val_curve.json").write_text(json.dumps(curve, indent=2), encoding="utf-8")
    lines = ["| Epoch | Val pass@1 | 95% CI | Solved | Avg tokens | Natural stop % |", "|---|---|---|---|---|---|"]
    for p in curve["val_pass"]:
        lines.append(f"| {p['epoch']} | {p['pass_at_1_pct']:.1f}% | {p['ci_lo_pct']}-{p['ci_hi_pct']} | {p['passed']}/{p['total']} "
                     f"| {p['avg_generated_tokens']} | {p['natural_stop_rate_pct']} |")
    lines += ["", "| Epoch | Eval loss |", "|---|---|"] + [f"| {e['epoch']:.2f} | {e['eval_loss']:.4f} |" for e in curve["eval_loss"]]
    lines += ["", f"Verdict: {curve['verdict']}"]
    (run_dir / "val_curve.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: table only (pip install matplotlib for val_curve.png)")
        return
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ep = [p["epoch"] for p in curve["val_pass"]]
    ax[0].errorbar(ep, [p["pass_at_1_pct"] for p in curve["val_pass"]],
                   yerr=[[p["pass_at_1_pct"] - p["ci_lo_pct"] for p in curve["val_pass"]],
                         [p["ci_hi_pct"] - p["pass_at_1_pct"] for p in curve["val_pass"]]], marker="o", capsize=3)
    ax[0].set(title="Validation pass@1 (%)", xlabel="epoch")
    ax[1].plot(ep, [p["avg_generated_tokens"] for p in curve["val_pass"]], marker="o")
    ax[1].set(title="Avg generated tokens", xlabel="epoch")
    ax[2].plot([e["epoch"] for e in curve["eval_loss"]], [e["eval_loss"] for e in curve["eval_loss"]], marker="o")
    ax[2].set(title="Eval loss", xlabel="epoch")
    fig.tight_layout()
    fig.savefig(run_dir / "val_curve.png", dpi=130)


def run_evals(run: str, adapter_dir: Path, with_base: bool, extra: list[str]) -> None:
    jobs = [(f"{run}-ep{k}", str(p)) for k, p in enumerate(epoch_checkpoints(adapter_dir), start=1)]
    if not jobs:
        raise SystemExit(f"no checkpoint-* dirs in {adapter_dir} (train with data.validation: true)")
    if with_base:
        jobs.insert(0, (f"{run}-ep0", BASE_MODEL))
    for tag, model in jobs:
        cmd = [sys.executable, "eval_ds1000.py", "--model", model, "--fold", "A", "--subset", "val", "--tag", tag, *extra]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run name (adapters/<run>, runs/<run>)")
    ap.add_argument("--eval", action="store_true", help="GPU: run eval_ds1000 --subset val on each epoch adapter first")
    ap.add_argument("--with_base", action="store_true", help="with --eval: also evaluate the base model as epoch 0")
    ap.add_argument("--extra", nargs="*", default=[], help="extra eval_ds1000 args, e.g. --batch_size 8")
    args = ap.parse_args()
    adapter_dir, run_dir = Path("adapters") / args.run, Path("runs") / args.run
    if args.eval:
        run_evals(args.run, adapter_dir, args.with_base, args.extra)
    log_path = run_dir / "loss_log.json"
    loss_log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
    write_outputs(collect(args.run, Path("eval_results") / "val", loss_log), run_dir)


if __name__ == "__main__":
    main()
