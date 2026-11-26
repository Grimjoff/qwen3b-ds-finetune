"""Headline figure for the README: DS-1000 fold-B pass@1 with 95% Wilson CIs, read from the committed result JSONs.

    python scripts/plot_headline.py            # writes docs/pass_at_1.png and docs/pass_at_1_dark.png

CPU only, needs matplotlib. Rows are fixed below; every value comes from `eval_results/<run>_latest.json`.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from modelquant.stats import wilson_ci  # noqa: E402

# (label, result file stem, fine-tuned?)
ROWS = [
    ("Qwen2.5-3B-Instruct", "Qwen2.5-3B-Instruct", False),
    ("  + BM25 3-shot prompting", "Qwen2.5-3B-Instruct-3shot-bm25", False),
    ("  SFT, raw targets (R1)", "sft-mix-raw-q3b-s42", True),
    ("  SFT, inline targets (R2)", "sft-mix-inline-q3b-s42", True),
    ("Qwen2.5-Coder-3B-Instruct", "Qwen2.5-Coder-3B-Instruct", False),
    ("  DS-only x3, overfit (R5b)", "sft-dsonlyx3-inline-c3b-s42", True),
    ("  RFT on own samples (R4)", "rft-mix-c3b-s42", True),
    ("  final recipe, seed 42 (R3)", "sft-mix-inline-c3b-s42", True),
    ("  final recipe, seed 1 (R8)", "sft-mix-inline-c3b-s1", True),
    ("  final recipe, seed 2 (R9)", "sft-mix-inline-c3b-s2", True),
]

THEMES = {
    "light": {"bg": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e6e6e6",
              "ft": "#257de0", "base": "#f47230", "suffix": ""},
    "dark": {"bg": "#191919", "text": "#efefef", "muted": "#9c9c9c", "grid": "#333333",
             "ft": "#338ced", "base": "#e76624", "suffix": "_dark"},
}


def load(stem: str) -> tuple[float, float, float, int, int]:
    s = json.loads((ROOT / "eval_results" / f"{stem}_latest.json").read_text(encoding="utf-8"))["summary"]
    k, n = s["passed_count"], s["total_count"]
    lo, hi = wilson_ci(k, n)
    return 100 * k / n, lo, hi, k, n


def plot(theme: dict, out: Path) -> None:
    data = [(label, *load(stem), ft) for label, stem, ft in ROWS]
    fig, ax = plt.subplots(figsize=(8.6, 4.9), dpi=160)
    fig.patch.set_facecolor(theme["bg"]); ax.set_facecolor(theme["bg"])
    ys = list(range(len(data)))[::-1]
    for y, (label, p, lo, hi, k, n, ft) in zip(ys, data):
        c = theme["ft"] if ft else theme["base"]
        ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([p], [y], s=46, color=c, edgecolor=theme["bg"], linewidth=2, zorder=3)
        ax.text(hi + 0.6, y, f"{p:.1f}%", va="center", ha="left", fontsize=8.5, color=theme["text"])
    ax.set_yticks(ys, [d[0] for d in data], fontsize=9, color=theme["text"])
    ax.set_xlim(20, 55)
    ax.set_xlabel("pass@1 on DS-1000 fold B (498 held-out problems), 95% Wilson CI", fontsize=9, color=theme["muted"])
    ax.tick_params(axis="x", colors=theme["muted"], labelsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=theme["grid"], lw=0.8); ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["grid"])
    h_ft = plt.Line2D([], [], color=theme["ft"], marker="o", lw=2, label="fine-tuned (QLoRA)")
    h_b = plt.Line2D([], [], color=theme["base"], marker="o", lw=2, label="no fine-tuning")
    ax.axhline(ys[3] - 0.5, color=theme["grid"], lw=0.8, zorder=1)   # q3b rows above, Coder-3B rows below
    leg = ax.legend(handles=[h_b, h_ft], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.5,
                    frameon=False)
    for t in leg.get_texts():
        t.set_color(theme["text"])
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=theme["bg"])
    plt.close(fig)
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    for th in THEMES.values():
        plot(th, ROOT / "docs" / f"pass_at_1{th['suffix']}.png")
