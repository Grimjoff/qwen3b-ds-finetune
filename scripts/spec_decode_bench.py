"""P6.1: speculative-decoding harness (GPU). Greedy, batch size 1, own draft/verify loop with acceptance stats.

    # prompt lookup (no draft model), fixed 50-problem latency subset:
    python scripts/spec_decode_bench.py --model models/<target> --draft_mode prompt_lookup --num_draft 4 --scope subset
    # model draft, whole fold B (acceptance rate + losslessness vs plain greedy; timings kept per problem):
    python scripts/spec_decode_bench.py --model models/<target> --draft unsloth/Qwen2.5-0.5B-Instruct --num_draft 4 --scope fold

Per problem it runs plain greedy (same cache machinery, one target pass per token) and speculative greedy and
compares the token ids. `--crosscheck_hf N` additionally compares the first N problems to HF `generate(assistant_model=)`.
Output: eval_results/spec/<target>__<draft>_k<k>_<scope>_<timestamp>.json (+ `_latest`); not picked up by the
accuracy leaderboard. Logic and JSON schema live in `modelquant/spec_decode.py` (CPU-tested).
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modelquant import spec_decode as sd  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="target model path")
    ap.add_argument("--draft", default=None, help="draft model path/id (draft_mode=model)")
    ap.add_argument("--draft_mode", choices=["model", "prompt_lookup"], default=None,
                    help="default: model if --draft is given, else prompt_lookup")
    ap.add_argument("--num_draft", type=int, default=4)
    ap.add_argument("--max_ngram", type=int, default=3, help="prompt lookup: longest n-gram to match")
    ap.add_argument("--fold", default="B")
    ap.add_argument("--scope", choices=["subset", "fold"], default="subset")
    ap.add_argument("--n_problems", type=int, default=50, help="size of the fixed subset (same rule as latency mode)")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--warmup_runs", type=int, default=3)
    ap.add_argument("--load_in_4bit", action="store_true", help="4-bit TARGET (not recommended for speed numbers)")
    ap.add_argument("--draft_4bit", action="store_true", help="load the draft in 4-bit (e.g. 1.5B next to the 3B target)")
    ap.add_argument("--crosscheck_hf", type=int, default=0, help="compare N problems with HF assisted generation")
    ap.add_argument("--store_text", action=argparse.BooleanOptionalAction, default=True,
                    help="store decoded plain/spec outputs per task (plain_text, spec_text) for CPU rescoring")
    ap.add_argument("--indices_from", default=None, metavar="JSON",
                    help="run only the problems whose spec output differed from plain greedy in this earlier result "
                         "JSON (scope label 'mismatch'; output name never overwrites the fold result)")
    ap.add_argument("--out_dir", default="eval_results/spec")
    args = ap.parse_args()
    mode = args.draft_mode or ("model" if args.draft else "prompt_lookup")
    if mode == "model" and not args.draft:
        ap.error("--draft is required for draft_mode=model")

    import torch
    from datasets import load_dataset
    import eval_ds1000 as ev  # imports unsloth first (heavy); reuses the loader, prompt and subset rule
    from modelquant.provenance import provenance
    from modelquant.ds1000_common import build_ds1000_prompt
    from modelquant.splits import SPLIT_PATH, fold_indices

    model, tok, stop_ids = ev.load_model(args.model, args.load_in_4bit)
    stop = set(stop_ids)
    target = sd.HFStepModel(model)
    draft_model = None
    if mode == "model":
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        kw = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)} \
            if args.draft_4bit else {"torch_dtype": torch.bfloat16}
        draft_model = AutoModelForCausalLM.from_pretrained(args.draft, device_map={"": 0}, **kw).eval()
        proposer = sd.ModelProposer(sd.HFStepModel(draft_model))
    else:
        proposer = sd.PromptLookupProposer(max_ngram=args.max_ngram)

    ds = load_dataset("xlangai/DS-1000", split="test")
    fold_idx = fold_indices(args.fold)
    subset = sd.select_subset(fold_idx, args.n_problems)
    indices = subset if args.scope == "subset" else fold_idx
    scope = args.scope
    if args.indices_from:
        indices = sd.select_mismatch_indices(json.loads(Path(args.indices_from).read_text(encoding="utf-8")))
        scope = "mismatch"
        if not indices:
            raise SystemExit(f"no mismatched problems in {args.indices_from}")
        print(f"Rerunning {len(indices)} mismatched problems from {args.indices_from}")
    sync = torch.cuda.synchronize

    def run(idx, timed=True):
        row = ds[idx]
        ids = tok([build_ds1000_prompt(row["prompt"])])["input_ids"][0]
        torch.cuda.reset_peak_memory_stats()
        plain = sd.plain_greedy(target, ids, stop, args.max_new_tokens, sync=sync)
        peak_p = torch.cuda.max_memory_allocated() / 2**20
        torch.cuda.reset_peak_memory_stats()
        spec = sd.speculative_greedy(target, proposer, ids, args.num_draft, stop, args.max_new_tokens, sync=sync)
        peak_s = torch.cuda.max_memory_allocated() / 2**20
        meta = {"dataset_index": idx, "problem_id": row["metadata"].get("problem_id", idx),
                "library": row["metadata"]["library"], "in_latency_subset": idx in set(subset)}
        p_rec = sd.problem_record(plain, meta, len(ids), peak_p, None)
        s_rec = sd.problem_record(spec, meta, len(ids), peak_s, plain["tokens"])
        if args.store_text:  # same decoding as eval_ds1000.generate_batched raw_output (stop token already excluded)
            s_rec["plain_text"] = tok.decode(plain["tokens"], skip_special_tokens=True)
            s_rec["spec_text"] = tok.decode(spec["tokens"], skip_special_tokens=True)
        return p_rec, s_rec, ids, spec["tokens"]

    for idx in indices[:args.warmup_runs]:
        run(idx)
    plain_tasks, spec_tasks, hf_checks = [], [], []
    t_start = time.time()
    for n, idx in enumerate(indices):
        p, s, ids, toks = run(idx)
        plain_tasks.append(p); spec_tasks.append(s)
        if n < args.crosscheck_hf and draft_model is not None:
            inp = torch.tensor([ids], device="cuda")
            try:
                out = model.generate(input_ids=inp, assistant_model=draft_model, max_new_tokens=args.max_new_tokens,
                                     do_sample=False, eos_token_id=stop_ids)[0][len(ids):].tolist()
                out, _ = sd._trim_at_stop(out, stop, args.max_new_tokens)
                hf_checks.append({"dataset_index": idx, "matches_spec_loop": out == toks})
            except (AttributeError, TypeError) as e:
                # Unsloth-patched generate returns tuple caches, which HF assisted decoding cannot crop
                # ('tuple' object has no attribute 'crop'); record it and keep the own-loop result.
                print(f"  HF crosscheck unavailable: {type(e).__name__}: {e}")
                hf_checks.append({"dataset_index": idx, "matches_spec_loop": None, "error": f"{type(e).__name__}: {e}"})
                args.crosscheck_hf = 0
        mm = "" if s["matches_plain_greedy"] else "  MISMATCH@%d" % s["first_mismatch"]
        print(f"[{n + 1}/{len(indices)}] toks {s['generated_tokens']} alpha {s['alpha']} "
              f"tok/pass {s['tokens_per_target_pass']:.2f} | plain {p['total']:.2f}s spec {s['total']:.2f}s{mm}")

    meta = {"target": args.model, "draft": args.draft, "draft_mode": mode, "num_draft": args.num_draft,
            "max_ngram": args.max_ngram if mode == "prompt_lookup" else None, "scope": scope,
            "indices_from": args.indices_from, "stores_text": args.store_text,
            "fold": args.fold.upper(), "max_new_tokens": args.max_new_tokens, "decoding": "greedy", "batch_size": 1,
            "precision": "4bit" if args.load_in_4bit else "16bit", "draft_precision": "4bit" if args.draft_4bit else "16bit",
            "backend": "own-loop hf-transformers DynamicCache", "gpu_device": torch.cuda.get_device_name(0),
            "subset": {"file": SPLIT_PATH.name, "seed": sd.SUBSET_SEED, "n": len(subset), "dataset_indices": subset},
            "harness_version": ev.HARNESS_VERSION, "timestamp": datetime.now().isoformat(),
            "warmup_runs": args.warmup_runs, "provenance": provenance(),
            "hf_crosscheck": {"n": len(hf_checks), "mismatches": sum(c["matches_spec_loop"] is False for c in hf_checks),
                              "errors": sum("error" in c for c in hf_checks),
                              "details": hf_checks}}
    rec = sd.build_record(meta, spec_tasks, args.num_draft, plain_tasks)
    if scope == "fold":  # latency numbers are only comparable on the fixed subset
        sub = set(subset)
        st = [t for t in spec_tasks if t["dataset_index"] in sub]; pt = [t for t in plain_tasks if t["dataset_index"] in sub]
        rec["summary"]["latency_subset"] = {"spec": sd.summarize(st, args.num_draft), "plain": sd.summarize(pt, args.num_draft),
                                            "speedup": sd.speedup(st, pt)}
    sd.validate_record(rec)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = sd.result_tag(Path(args.model).name, Path(args.draft).name if args.draft else None, args.num_draft, scope,
                        draft_4bit=args.draft_4bit)
    for p in (out_dir / f"{tag}_{datetime.now():%Y%m%d_%H%M%S}.json", out_dir / f"{tag}_latest.json"):
        p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    s = rec["summary"]
    print(json.dumps({k: s["spec"].get(k) for k in ("alpha", "alpha_ci95", "tokens_per_target_pass", "lossless_mismatches")}),
          "speedup:", s.get("speedup"), f"| {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
