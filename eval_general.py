"""General-coding regression check (P1.4): HumanEval+ and MBPP+ via evalplus, greedy.

Stages (evalplus' sandbox needs Linux; generation and sanitizing run anywhere):

  1. generate  (GPU, any OS):   python eval_general.py --model <path-or-hf-name> [--tag NAME]
     -> eval_results/general/<tag>/{humaneval,mbpp}_samples.jsonl (sanitized) and sanitizes immediately.
        Scores too if evalplus can run here (Linux/WSL/Kaggle).
  2. sanitize  (any OS, no GPU; idempotent):  python eval_general.py --sanitize eval_results/general/<tag>
     -> solution = evalplus.sanitize(raw) cut to the entry point (primary, "capability"),
        raw_solution = the completion as generated; also writes *_samples_raw.jsonl ("behaviour as run").
  3. score     (Linux/Docker/WSL/Kaggle):     python eval_general.py --score eval_results/general/<tag>
     -> results.json with `results` (sanitized) and `results_raw`, incl. per-task pass flags for paired tests.
        Windows: scripts/score_general_docker.ps1 <dir> runs this inside the ganler/evalplus image.

  Report: python eval_general.py --report [--base TAG]  -> sanitized + raw tables, truncation counts, paired
  McNemar vs each run's own base (inferred; --base forces one), writes eval_results/general/GENERAL.md

Pip: `pip install evalplus`. Prompts use the model's default chat template (no DS-1000 system prompt), so
every model is asked the same thing. pass@1 is reported for the base tests ("HumanEval", "MBPP") and for
the extended tests ("HumanEval+", "MBPP+").
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from modelquant.provenance import provenance

OUT_ROOT = Path("eval_results/general")
DATASETS = {"humaneval": "HumanEval", "mbpp": "MBPP"}
INSTRUCTION = "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
RESPONSE_PREFIX = "Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:"
HARNESS_VERSION = "general-2026-11-19"


def load_problems(name: str) -> dict:
    from evalplus.data import get_human_eval_plus, get_mbpp_plus
    return get_human_eval_plus() if name == "humaneval" else get_mbpp_plus()


def build_prompt(tokenizer, task_prompt: str) -> str:
    """evalplus' instruction-model format: user asks for a code block; the reply is primed with a fixed
    sentence plus an opened ```python fence, so the model continues directly with code."""
    user = f"{INSTRUCTION}\n```\n{task_prompt.strip()}\n```\n"
    chat = tokenizer.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                         add_generation_prompt=True)
    return chat + f"{RESPONSE_PREFIX}\n```python\n"


def extract_code(completion: str) -> str:
    """The prompt already opened the code fence, so the completion is code up to the closing fence."""
    return completion.split("```")[0].strip("\n") + "\n"


def sanitize_samples(out_dir: Path) -> None:
    """Sanitize every *_samples.jsonl in place (solution <- sanitized, raw_solution kept) and write a
    *_samples_raw.jsonl next to it. Idempotent: always re-derives from raw_solution when present."""
    from evalplus.sanitize import sanitize
    for name in DATASETS:
        path = out_dir / f"{name}_samples.jsonl"
        if not path.exists():
            continue
        problems = load_problems(name)
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        empty = 0
        for r in rows:
            r.setdefault("raw_solution", r["solution"])
            r["solution"] = sanitize(r["raw_solution"], problems[r["task_id"]]["entry_point"])
            empty += not r["solution"].strip()
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        with open(out_dir / f"{name}_samples_raw.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps({"task_id": r["task_id"], "solution": r["raw_solution"]}) + "\n" for r in rows)
        print(f"[{name}] sanitized {len(rows)} samples ({empty} empty after sanitizing)")


def generate(args) -> Path:
    from eval_ds1000 import load_model, generate_batched  # imports unsloth first (must precede transformers)
    out_dir = OUT_ROOT / (args.tag or Path(args.model.rstrip("/\\")).name)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer, stop_ids = load_model(args.model, args.load_in_4bit)

    meta = {"model": args.model, "tag": out_dir.name, "precision": "4bit" if args.load_in_4bit else "16bit",
            "max_new_tokens": args.max_new_tokens, "harness_version": HARNESS_VERSION,
            "timestamp": datetime.now().isoformat(timespec="seconds"), "datasets": {},
            "provenance": provenance()}
    t_start = time.time()
    for name in args.datasets:
        problems = load_problems(name)
        ids = list(problems)[: args.limit]
        prompts = [build_prompt(tokenizer, problems[t]["prompt"]) for t in ids]
        print(f"[{name}] generating {len(ids)} solutions")
        outs = generate_batched(model, tokenizer, prompts, stop_ids, args.max_new_tokens, args.batch_size)
        with open(out_dir / f"{name}_samples.jsonl", "w", encoding="utf-8") as f:
            for t, o in zip(ids, outs):
                f.write(json.dumps({"task_id": t, "solution": extract_code(o["raw_output"]),
                                    "stop_reason": o["stop_reason"]}) + "\n")
        meta["datasets"][name] = {"n": len(ids), "truncated": sum(o["stop_reason"] == "MAX_TOKENS" for o in outs)}
    meta["generation_seconds"] = round(time.time() - t_start, 1)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sanitize_samples(out_dir)
    return out_dir


def _score_variant(out_dir: Path, suffix: str) -> dict:
    """Run evalplus on {name}_samples{suffix}.jsonl for every dataset present."""
    results = {}
    for name in DATASETS:
        samples = out_dir / f"{name}_samples{suffix}.jsonl"
        if not samples.exists():
            continue
        subprocess.run([sys.executable, "-m", "evalplus.evaluate", "--dataset", name,
                        "--samples", str(samples), "--i-just-wanna-run"], check=True)
        raw = json.loads((out_dir / f"{name}_samples{suffix}_eval_results.json").read_text(encoding="utf-8"))["eval"]
        # greedy => one sample per task; per task: [base passes, base and plus pass]
        tasks = {t: [r[0]["base_status"] == "pass", r[0]["base_status"] == "pass" and r[0]["plus_status"] == "pass"]
                 for t, r in raw.items()}
        results[name] = {"n": len(tasks), "base_pass": sum(b for b, _ in tasks.values()),
                         "plus_pass": sum(p for _, p in tasks.values()), "tasks": tasks}
    return results


def score(out_dir: Path) -> dict | None:
    """Score the sanitized (primary) and raw samples in out_dir; write results.json. Needs Linux."""
    if platform.system() == "Windows":
        print(f"evalplus' sandbox needs Linux. Run: scripts/score_general_docker.ps1 {out_dir}\n"
              f"(or copy it to WSL/Kaggle and run: python eval_general.py --score {out_dir})")
        return None
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"tag": out_dir.name}
    sanitize_samples(out_dir)  # idempotent; guarantees *_samples_raw.jsonl exists
    meta["harness_version"] = HARNESS_VERSION
    meta["results"] = _score_variant(out_dir, "")
    meta["results_raw"] = _score_variant(out_dir, "_raw")
    (out_dir / "results.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for key in ("results", "results_raw"):
        for name, r in meta[key].items():
            print(f"{key} {DATASETS[name]}: {100*r['base_pass']/r['n']:.1f}%  "
                  f"{DATASETS[name]}+: {100*r['plus_pass']/r['n']:.1f}%")
    return meta["results"]


def _table(runs: list[dict], key: str) -> list[str]:
    from modelquant.stats import wilson_ci
    cols = [(n, k) for n in DATASETS for k in ("base_pass", "plus_pass")]
    head = ["Model", "Precision"] + [DATASETS[n] + ("+" if k == "plus_pass" else "") for n, k in cols] + ["Truncated"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in runs:
        cells = [r["tag"], r.get("precision", "?")]
        for n, k in cols:
            d = r.get(key, {}).get(n)
            if not d:
                cells.append("–")
                continue
            lo, hi = wilson_ci(d[k], d["n"])
            cells.append(f"{100*d[k]/d['n']:.1f}% [{lo:.1f}, {hi:.1f}] ({d[k]}/{d['n']})")
        tr = {n: v.get("truncated") for n, v in r.get("datasets", {}).items()}
        cells.append(", ".join(f"{n} {v}" for n, v in tr.items()) or "–")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _paired(base: dict, run: dict, key: str) -> list[str]:
    """Paired McNemar of run vs base on the strict '+' criterion, per dataset and pooled."""
    from modelquant.stats import mcnemar_exact
    pooled = [0, 0, 0]  # n, only run, only base
    out = []
    for name in DATASETS:
        tb = base.get(key, {}).get(name, {}).get("tasks")
        tr = run.get(key, {}).get(name, {}).get("tasks")
        if not tb or not tr:
            continue
        ids = sorted(set(tb) & set(tr))
        a = sum(tr[t][1] and not tb[t][1] for t in ids)
        b = sum(tb[t][1] and not tr[t][1] for t in ids)
        pooled = [pooled[0] + len(ids), pooled[1] + a, pooled[2] + b]
        out.append((DATASETS[name] + "+", len(ids), a, b))
    if pooled[0]:
        out.append(("pooled (HE+ + MBPP+)", *pooled))
    rows = []
    for lbl, m, a, b in out:
        p = mcnemar_exact(a, b)
        flag = " **FLAG**" if lbl.startswith("pooled") and b > a and p < 0.05 else ""
        rows.append(f"| {run['tag']} vs {base['tag']} | {lbl} | {m} | {a} | {b} | {100*(a-b)/m:+.1f} pp | {p:.3f}{flag} |")
    return rows


RUNS_ROOT = Path("runs")
LEGACY_BASES = {"Instruct_Aligned": "Qwen2.5-3B-Instruct", "Instruct_Baseline": "Qwen2.5-3B-Instruct"}
REFERENCE_PAIR = ("Qwen2.5-Coder-3B-Instruct", "Qwen2.5-3B-Instruct")  # (run, base): reference comparison, not a fine-tune


def _tag_of(model: str) -> str:
    """Last path component of a model id or path (handles both separators)."""
    return str(model).replace("\\", "/").rstrip("/").split("/")[-1]


def infer_base(run: dict, runs_root: Path = RUNS_ROOT) -> str | None:
    """Tag of the base model a run was fine-tuned from, or None if the run is itself a base.

    Order: runs/<name>/config.yaml `base_model` (for models/<name>), then LEGACY_BASES, else None
    (hub ids and unknown local models are treated as bases / not paired)."""
    model = str(run.get("model", "")).strip()
    name = _tag_of(model) if model else run.get("tag", "")
    cfg = runs_root / name / "config.yaml"
    if cfg.is_file():
        for line in cfg.read_text(encoding="utf-8").splitlines():
            if line.startswith("base_model:"):
                return _tag_of(line.split(":", 1)[1].strip().strip("'\""))
    return LEGACY_BASES.get(name)


def report(base_tag: str | None = None, runs_root: Path = RUNS_ROOT) -> str:
    """base_tag=None: pair every run with its own inferred base; a tag forces the old single-base behaviour."""
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT_ROOT.glob("*/results.json"))]
    if not runs:
        return "No scored runs in eval_results/general/."
    by_tag = {r["tag"]: r for r in runs}
    pairs = []  # (run, base)
    for r in runs:
        if base_tag is not None:
            bt = base_tag if r["tag"] != base_tag else None
        else:
            bt = infer_base(r, runs_root)
            if bt is None and r["tag"] == REFERENCE_PAIR[0]:
                bt = REFERENCE_PAIR[1]
        if bt in by_tag:
            pairs.append((r, by_tag[bt]))
    text = "### Sanitized (capability, primary)\n\n" + "\n".join(_table(runs, "results")) + "\n"
    if any("results_raw" in r for r in runs):
        text += "\n### Raw (behaviour as run)\n\n" + "\n".join(_table(runs, "results_raw")) + "\n"
    for key, title in (("results", "Paired vs own base, sanitized"), ("results_raw", "Paired vs own base, raw")):
        rows = [l for r, b in pairs for l in _paired(b, r, key)]
        if rows:
            text += (f"\n### {title} (strict '+' criterion, exact McNemar; FLAG = pooled drop with p < 0.05)\n\n"
                     "| Comparison | Set | n | only run | only base | diff | p |\n|---|---|---|---|---|---|---|\n"
                     + "\n".join(rows) + "\n")
    text += "\nGreedy pass@1, 95% Wilson CIs. Harness: " + ", ".join(sorted({r.get("harness_version", "?") for r in runs})) + "\n"
    (OUT_ROOT / "GENERAL.md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="HumanEval+/MBPP+ regression check")
    ap.add_argument("--model", default="unsloth/Qwen2.5-3B-Instruct")
    ap.add_argument("--tag", default=None, help="Output folder name (default: model folder name)")
    ap.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    ap.add_argument("--limit", type=int, default=None, help="Only the first N problems per dataset (debugging)")
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--sanitize", type=str, default=None, metavar="DIR", help="Sanitize an existing samples dir (any OS)")
    ap.add_argument("--score", type=str, default=None, metavar="DIR", help="Only score an existing samples dir (Linux)")
    ap.add_argument("--base", default=None, help="Force one base tag for all paired tests in --report (default: each run vs its own base)")
    ap.add_argument("--report", action="store_true", help="Print the tables from scored runs")
    ap.add_argument("--keep_merged", action="store_true", help="keep the on-demand rebuilt models/_tmp_<run> after exit")
    a = ap.parse_args()
    if a.keep_merged:
        os.environ["MODELQUANT_KEEP_MERGED"] = "1"
    if a.report:
        print(report(a.base))
    elif a.sanitize:
        sanitize_samples(Path(a.sanitize))
    elif a.score:
        score(Path(a.score))
    else:
        d = generate(a)
        score(d)
