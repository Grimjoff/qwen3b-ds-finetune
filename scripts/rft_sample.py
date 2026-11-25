"""P2.4 step 1 (GPU, no training): sample k completions per fold-A training problem from a model.

    python scripts/rft_sample.py --model unsloth/Qwen2.5-Coder-3B-Instruct --tag c3b-k8-s42

Problems: fold A minus the frozen validation subset (`train_indices("A", True)`), i.e. exactly the DS-1000 problems an
SFT run with `data.validation: true` trains on. Prompts come from `build_ds1000_prompt` (same as train and eval).
Sampling: T=0.8, top_p=0.95 (TASKS.md P2.4), `max_new_tokens` 256 like the eval harness (longer samples would fail the
eval cap anyway). Output `rft_data/<tag>/samples.jsonl`, appended per batch, so a crash/Ctrl-C loses at most one
batch: rerun the same command and finished problems are skipped. Meta (model, sampling params, seed, provenance) in
`rft_data/<tag>/sample_meta.json`. Then run `scripts/rft_score.py`.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from unsloth import FastLanguageModel  # noqa: E402,F401  (must come before transformers)
import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402

import eval_ds1000 as E  # noqa: E402
from modelquant.ds1000_common import build_ds1000_prompt  # noqa: E402
from modelquant.provenance import provenance  # noqa: E402
from modelquant.rft import read_jsonl  # noqa: E402
from modelquant.splits import train_indices  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model to sample from (HF name or models/<run> path); sample from <base> itself")
    ap.add_argument("--tag", required=True, help="output folder name under rft_data/, e.g. c3b-k8-s42")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=2, help="problems per generate call (batch_size*k sequences)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="first N problems only (smoke test)")
    ap.add_argument("--load_in_4bit", action="store_true", help="default is 16-bit, like the eval")
    args = ap.parse_args()

    out_dir = ROOT / "rft_data" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_path = out_dir / "samples.jsonl"
    indices = train_indices("A", with_validation=True)
    if args.limit:
        indices = indices[:args.limit]
    done = {r["dataset_index"] for r in read_jsonl(samples_path)} if samples_path.exists() else set()
    todo = [i for i in indices if i not in done]
    print(f"{len(indices)} problems, {len(done)} already sampled, {len(todo)} to do (k={args.k}, T={args.temperature})")

    meta = {"model": args.model, "k": args.k, "temperature": args.temperature, "top_p": args.top_p,
            "max_new_tokens": args.max_new_tokens, "seed": args.seed, "fold": "A", "excludes_validation_subset": True,
            "n_problems": len(indices), "precision": E._precision(args.load_in_4bit),
            "torch": torch.__version__, "provenance": provenance()}
    (out_dir / "sample_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if not todo:
        print("nothing to do")
        return

    model, tokenizer, stop_ids = E.load_model(args.model, args.load_in_4bit)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    terminators = set(stop_ids) | {tokenizer.pad_token_id}
    ds = load_dataset("xlangai/DS-1000", split="test")
    torch.manual_seed(args.seed)

    t0 = time.perf_counter()
    for b in range(0, len(todo), args.batch_size):
        idxs = todo[b:b + args.batch_size]
        rows = [ds[i] for i in idxs]
        prompts = [build_ds1000_prompt(r["prompt"]) for r in rows]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=True,
                                 temperature=args.temperature, top_p=args.top_p, num_return_sequences=args.k,
                                 eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id)
        records = []
        for j, seq in enumerate(gen[:, in_len:].tolist()):   # sequences are grouped per prompt: j // k
            p, s = divmod(j, args.k)
            n, hit_stop = len(seq), False
            for pos, tid in enumerate(seq):
                if tid in terminators:
                    n, hit_stop = pos, True
                    break
            records.append({
                "dataset_index": idxs[p], "sample_id": s, "problem_id": rows[p]["metadata"].get("problem_id", idxs[p]),
                "library": rows[p]["metadata"]["library"], "generated_tokens": n,
                "stop_reason": "EOS_TOKEN" if hit_stop else "MAX_TOKENS",
                "raw_output": tokenizer.decode(seq[:n], skip_special_tokens=True)})
        with open(samples_path, "a", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  sampled {min(b + args.batch_size, len(todo))}/{len(todo)} problems "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)
        del enc, gen
        torch.cuda.empty_cache()
    print(f"Done: {samples_path}. Next: python scripts/rft_score.py --tag {args.tag}")


if __name__ == "__main__":
    main()
