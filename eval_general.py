"""General-coding regression check (P1.4): HumanEval+ and MBPP+ via evalplus, greedy.

Two stages, because evalplus' sandbox needs Linux (resource/signal) while generation runs fine on Windows:

  1. generate  (GPU, any OS):   python eval_general.py --model <path-or-hf-name> [--tag NAME]
     -> eval_results/general/<tag>/{humaneval,mbpp}_samples.jsonl
     and, if evalplus can run here (Linux/WSL/Kaggle), scores immediately.
  2. score     (Linux/WSL/Kaggle): python eval_general.py --score eval_results/general/<tag>
     -> eval_results/general/<tag>/results.json

  Report: python eval_general.py --report   -> prints a markdown table (base vs fine-tunes) and writes
  eval_results/general/GENERAL.md

Pip: `pip install evalplus`. Prompts use the model's default chat template (no DS-1000 system prompt), so
every model is asked the same thing. pass@1 is reported for the base tests ("HumanEval", "MBPP") and for
the extended tests ("HumanEval+", "MBPP+").
"""
import argparse
from datetime import datetime
import json
import platform
import re
import subprocess
import sys
from pathlib import Path

OUT_ROOT = Path("eval_results/general")
DATASETS = {"humaneval": "HumanEval", "mbpp": "MBPP"}
INSTRUCTION = "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
RESPONSE_PREFIX = "Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:"
HARNESS_VERSION = "general-2026-11-18"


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


def generate(args) -> Path:
    from eval_ds1000 import load_model, generate_batched  # imports unsloth first (must precede transformers)
    out_dir = OUT_ROOT / (args.tag or Path(args.model.rstrip("/\\")).name)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer, stop_ids = load_model(args.model, args.load_in_4bit)

    meta = {"model": args.model, "tag": out_dir.name, "precision": "4bit" if args.load_in_4bit else "16bit",
            "max_new_tokens": args.max_new_tokens, "harness_version": HARNESS_VERSION,
            "timestamp": datetime.now().isoformat(timespec="seconds"), "datasets": {}}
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
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir


def score(out_dir: Path) -> dict | None:
    """Run evalplus on every *_samples.jsonl in out_dir and write results.json. Needs Linux."""
    if platform.system() == "Windows":
        print(f"evalplus' sandbox needs Linux. Copy {out_dir} to WSL/Kaggle and run:\n"
              f"  python eval_general.py --score {out_dir}")
        return None
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"tag": out_dir.name}
    results = {}
    for name in DATASETS:
        samples = out_dir / f"{name}_samples.jsonl"
        if not samples.exists():
            continue
        subprocess.run([sys.executable, "-m", "evalplus.evaluate", "--dataset", name,
                        "--samples", str(samples), "--i-just-wanna-run"], check=True)
        raw = json.loads((out_dir / f"{name}_samples_eval_results.json").read_text(encoding="utf-8"))["eval"]
        n = len(raw)
        # greedy => one sample per task; "pass" means status == "pass"
        base = sum(r[0]["base_status"] == "pass" for r in raw.values())
        plus = sum(r[0]["base_status"] == "pass" and r[0]["plus_status"] == "pass" for r in raw.values())
        results[name] = {"n": n, "base_pass": base, "plus_pass": plus}
    meta["results"] = results
    (out_dir / "results.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for name, r in results.items():
        print(f"{DATASETS[name]}: {100*r['base_pass']/r['n']:.1f}%  {DATASETS[name]}+: {100*r['plus_pass']/r['n']:.1f}%")
    return results


def report() -> str:
    runs = []
    for p in sorted(OUT_ROOT.glob("*/results.json")):
        runs.append(json.loads(p.read_text(encoding="utf-8")))
    if not runs:
        return "No scored runs in eval_results/general/."
    from stats import wilson_ci
    cols = [(n, k) for n in DATASETS for k in ("base_pass", "plus_pass")]
    head = ["Model", "Precision"] + [DATASETS[n] + ("+" if k == "plus_pass" else "") for n, k in cols]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in runs:
        cells = [r["tag"], r.get("precision", "?")]
        for n, k in cols:
            d = r["results"].get(n)
            if not d:
                cells.append("–")
                continue
            lo, hi = wilson_ci(d[k], d["n"])
            cells.append(f"{100*d[k]/d['n']:.1f}% [{lo:.1f}, {hi:.1f}] ({d[k]}/{d['n']})")
        lines.append("| " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n\nGreedy pass@1, 95% Wilson CIs. Harness: " + ", ".join(sorted({r.get("harness_version", "?") for r in runs})) + "\n"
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
    ap.add_argument("--score", type=str, default=None, metavar="DIR", help="Only score an existing samples dir (Linux)")
    ap.add_argument("--report", action="store_true", help="Print the table from scored runs")
    a = ap.parse_args()
    if a.report:
        print(report())
    elif a.score:
        score(Path(a.score))
    else:
        d = generate(a)
        score(d)
