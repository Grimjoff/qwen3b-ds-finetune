"""Cross-run table: config, data, training curves, val pass@1, fold-B and general results per run.

Usage: python scripts/runs_table.py [--out RUNS.md] [--runs runs] [--results eval_results]
Everything missing is shown as a dash, so it works for runs that are still in progress.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from modelquant.stats import mcnemar_exact, wilson_ci  # noqa: E402

DASH = "–"
BASE_REFS = [("Qwen2.5-3B-Instruct", None), ("Qwen2.5-Coder-3B-Instruct", "Qwen2.5-3B-Instruct")]  # (tag, base tag)
LIBS = ["Pandas", "Numpy", "Matplotlib", "Scipy", "Sklearn", "Pytorch", "Tensorflow"]


def _load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _tag_of(model: str) -> str:
    return str(model).replace("\\", "/").rstrip("/").split("/")[-1]


def _short_commit(g: str | None) -> str:
    if not g:
        return DASH
    return g.replace("+dirty", "")[:7] + ("+dirty" if g.endswith("+dirty") else "")


def loss_stats(log: list | None) -> dict:
    out = {}
    if not log:
        return out
    steps = [e["step"] for e in log if "step" in e]
    if steps:
        out["steps"] = max(steps)
    train = [e["loss"] for e in log if "loss" in e]
    if train:
        out["final_train"] = train[-1]
    ev = [e["eval_loss"] for e in log if "eval_loss" in e]
    if ev:
        out["min_eval"], out["final_eval"] = min(ev), ev[-1]
    return out


def general_delta(tag: str, base_tag: str | None, gen_root: Path) -> tuple | None:
    """(delta_pp, p, n) pooled HumanEval+ + MBPP+, strict plus criterion, sanitized, vs base."""
    if not base_tag:
        return None
    r, b = (_load(gen_root / t / "results.json") for t in (tag, base_tag))
    if not r or not b:
        return None
    n = a = c = 0
    for name, d in r.get("results", {}).items():
        tr, tb = d.get("tasks"), b.get("results", {}).get(name, {}).get("tasks")
        if not tr or not tb:
            continue
        ids = set(tr) & set(tb)
        n += len(ids)
        a += sum(tr[t][1] and not tb[t][1] for t in ids)
        c += sum(tb[t][1] and not tr[t][1] for t in ids)
    return (100 * (a - c) / n, mcnemar_exact(a, c), n) if n else None


def rft_rows(cfg: dict, root: Path) -> str | None:
    data = cfg.get("data") or {}
    if not data.get("rft_path") or "rft" not in (data.get("sources") or []):
        return None
    st = _load(root / Path(data["rft_path"]).parent / "rft_build_stats.json")
    if not st or "rows_by_library" not in st:
        return DASH
    libs = ", ".join(f"{k} {v}" for k, v in st["rows_by_library"].items())
    return f"{libs} (cap {st.get('cap', '?')}, {st.get('selected_rows', '?')} rows)"


def fold_b(ev: dict | None) -> dict:
    if not ev:
        return {}
    s = ev.get("summary", {})
    out = {"passed": s.get("passed_count"), "total": s.get("total_count"), "pct": s.get("pass_at_1_pct"),
           "toks": s.get("avg_generated_tokens"), "libs": ev.get("per_library", {})}
    if out["total"]:
        out["ci"] = wilson_ci(out["passed"], out["total"])
    return out


def collect_run(name: str, runs_dir: Path, res_dir: Path, root: Path) -> dict | None:
    import yaml
    d = runs_dir / name
    log, ev = _load(d / "loss_log.json"), _load(res_dir / f"{name}_latest.json")
    if log is None and ev is None:
        return None  # dry-run folder: no results
    cfg = {}
    if (d / "config.yaml").exists():
        cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) or {}
    data, lora, train = cfg.get("data") or {}, cfg.get("lora") or {}, cfg.get("train") or {}
    meta = _load(d / "meta.json") or {}
    vc = _load(d / "val_curve.json") or {}
    base = _tag_of(cfg["base_model"]) if cfg.get("base_model") else None
    row = {
        "run": name, "base": base, "sources": "+".join(data.get("sources") or []) or DASH,
        "style": data.get("target_style"),
        "lora": f"{lora.get('r', '?')}/{lora.get('alpha', '?')}" if lora else None,
        "lr": train.get("lr"), "epochs": train.get("epochs"), "seed": cfg.get("seed"),
        "validation": data.get("validation"),
        "counts": ", ".join(f"{k} {v}" for k, v in (meta.get("data_counts") or {}).items() if not k.startswith("_")) or None,
        "total_rows": meta.get("total_rows"), "val_rows": meta.get("validation_rows"),
        "commit": _short_commit(meta.get("git_commit")),
        **loss_stats(log),
        "val_pass": "/".join(f"{v['pass_at_1_pct']:.1f}" for v in vc.get("val_pass", [])) or None,
        "rft": rft_rows(cfg, root),
        "general": general_delta(name, base, res_dir / "general"),
        "trained": True,
    }
    row.update(fold_b(ev))
    return row


def collect_ref(tag: str, base: str | None, res_dir: Path) -> dict | None:
    ev = _load(res_dir / f"{tag}_latest.json")
    if not ev:
        return None
    return {"run": tag + " (no FT)", "sources": DASH, **fold_b(ev), "general": general_delta(tag, base, res_dir / "general")}


def _f(v, fmt="{}"):
    return DASH if v is None or v == DASH else fmt.format(v)


def _table(head: list[str], cells: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(c) + " |" for c in cells]) + "\n"


def render(rows: list[dict]) -> str:
    trained = [r for r in rows if r.get("trained")]
    cfg = _table(["Run", "Base", "Sources", "Style", "LoRA r/a", "LR", "Ep", "Seed", "Val", "Data counts", "Rows (val)", "Commit"],
                 [[r["run"], _f(r.get("base")), r["sources"], _f(r.get("style")), _f(r.get("lora")), _f(r.get("lr")),
                   _f(r.get("epochs")), _f(r.get("seed")), _f(r.get("validation")), _f(r.get("counts")),
                   f"{r['total_rows']} ({r['val_rows']})" if r.get("total_rows") is not None else DASH, _f(r.get("commit"))]
                  for r in trained])

    def gen(r):
        g = r.get("general")
        return f"{g[0]:+.1f} pp (p={g[1]:.3f})" if g else DASH

    res = _table(["Run", "Steps", "Train loss (final)", "Eval loss min/final", "Val pass@1 per epoch (%)", "Fold-B pass@1", "Passed",
                  "95% CI", "Avg gen tokens", "General pooled vs base (sanitized)"],
                 [[r["run"], _f(r.get("steps")), _f(r.get("final_train"), "{:.3f}"),
                   f"{r['min_eval']:.3f} / {r['final_eval']:.3f}" if "min_eval" in r else DASH,
                   _f(r.get("val_pass")), _f(r.get("pct"), "{:.1f}%"),
                   f"{r['passed']}/{r['total']}" if r.get("passed") is not None else DASH,
                   f"[{r['ci'][0]:.1f}, {r['ci'][1]:.1f}]" if "ci" in r else DASH,
                   _f(r.get("toks")), gen(r)] for r in rows])

    def lib(r, k):
        d = (r.get("libs") or {}).get(k)
        return f"{d['pass_rate_pct']:.1f}" if d else DASH

    libs = _table(["Run"] + LIBS, [[r["run"]] + [lib(r, k) for k in LIBS] for r in rows])
    rft = [f"- **{r['run']}**: {r['rft']}" for r in rows if r.get("rft")]
    out = ["# Runs\n",
           "Generated by `python scripts/runs_table.py --out RUNS.md`; do not edit by hand. Fold-B = DS-1000 fold B, greedy pass@1. "
           "General = HumanEval+ and MBPP+ pooled, strict plus criterion, sanitized, exact McNemar vs the run's own base. "
           "A dash means the piece does not exist (yet).\n",
           "## Config and data\n", cfg, "## Training and results\n", res, "## Fold-B pass@1 by library (%)\n", libs]
    if rft:
        out += ["## RFT data (rows by library)\n", "\n".join(rft) + "\n"]
    return "\n".join(out)


def build(runs_dir: Path, res_dir: Path, root: Path = Path(".")) -> str:
    rows = [r for t, b in BASE_REFS if (r := collect_ref(t, b, res_dir))]
    if runs_dir.is_dir():
        rows += [r for p in sorted(runs_dir.iterdir())
                 if p.is_dir() and not p.name.startswith("_") and (r := collect_run(p.name, runs_dir, res_dir, root))]
    return render(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--results", default=str(ROOT / "eval_results"))
    ap.add_argument("--out", default=None, help="also write markdown here (e.g. RUNS.md)")
    a = ap.parse_args()
    text = build(Path(a.runs), Path(a.results), ROOT)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
