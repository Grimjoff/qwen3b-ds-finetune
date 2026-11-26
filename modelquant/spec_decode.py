"""P6.1: greedy speculative decoding with explicit acceptance accounting.

Pure Python at import time (no torch), so the loop, metrics and JSON schema are unit-tested on CPU with fakes.
`HFStepModel` (torch, imported lazily) wraps a HF causal LM + DynamicCache behind the small `StepModel` interface.

Algorithm (greedy, lossless up to numerics): the draft proposes up to k tokens, the target scores
[last_token, d1..dk] in ONE forward pass, the longest prefix with d_i == target greedy is accepted, plus one token
of the target's own (the correction or, if all k matched, the bonus token). Output == plain greedy of the target.

Accounting per problem: `proposed` = draft tokens offered, `accepted` = those the target kept (the bonus/
correction token is not counted as accepted), `target_passes` = target forward passes including the prefill
(which also yields the first token), `draft_passes` likewise. alpha = accepted / proposed;
tokens per target pass = tokens / target_passes.
"""
from __future__ import annotations

import time
from typing import Callable, Protocol

import numpy as np

SCHEMA_VERSION = 1
SUBSET_SEED = 0  # same seed/rule as eval_ds1000.latency_subset (LATENCY_SEED), so the 50 problems are identical


# --------------------------------------------------------------------------- interfaces

class StepModel(Protocol):
    """Greedy next-token model with a KV cache of `length` tokens."""
    length: int

    def reset(self) -> None: ...

    def extend(self, tokens: list[int]) -> list[int]:
        """Feed `tokens` after the cached ones; return the greedy next token after EACH fed position."""

    def truncate(self, length: int) -> None:
        """Drop cache entries beyond `length` tokens."""


class Proposer(Protocol):
    def reset(self) -> None: ...

    def propose(self, seq: list[int], k: int) -> tuple[list[int], int]:
        """Up to k draft tokens continuing `seq`. Returns (tokens, draft_forward_passes_used)."""

    def rollback(self, keep: int) -> None:
        """The verified sequence now has `keep` tokens that are valid (drop draft state beyond it)."""


# --------------------------------------------------------------------------- proposers

class ModelProposer:
    """Draft = a small model with its own KV cache. Feeds whatever part of `seq` it has not yet consumed."""

    def __init__(self, model: StepModel):
        self.model = model

    def reset(self) -> None:
        self.model.reset()

    def propose(self, seq, k):
        out, passes = [], 0
        cur = list(seq)
        for _ in range(k):
            pending = cur[self.model.length:]
            nxt = self.model.extend(pending)[-1]
            passes += 1
            out.append(nxt)
            cur.append(nxt)
        return out, passes

    def rollback(self, keep):
        if self.model.length > keep:
            self.model.truncate(keep)


class PromptLookupProposer:
    """Draft = copy the continuation of the latest earlier occurrence of the current n-gram suffix (no model)."""

    def __init__(self, max_ngram: int = 3, min_ngram: int = 1):
        self.max_ngram, self.min_ngram = max_ngram, min_ngram

    def reset(self) -> None:
        pass

    def rollback(self, keep):
        pass

    def propose(self, seq, k):
        return prompt_lookup(seq, k, self.max_ngram, self.min_ngram), 0


def prompt_lookup(seq: list[int], k: int, max_ngram: int = 3, min_ngram: int = 1) -> list[int]:
    """Longest-suffix-first n-gram match: find the most recent earlier occurrence of seq[-n:] and return up to k
    tokens that followed it. Empty list if nothing matches."""
    L = len(seq)
    for n in range(min(max_ngram, L - 1), min_ngram - 1, -1):
        suffix = seq[L - n:]
        for start in range(L - n - 1, -1, -1):  # most recent first, excluding the suffix itself
            if seq[start:start + n] == suffix:
                cont = seq[start + n:start + n + k]
                if cont:
                    return cont
    return []


# --------------------------------------------------------------------------- decoding loops

def _trim_at_stop(tokens: list[int], stop_ids: set[int], max_new: int) -> tuple[list[int], str]:
    """Cut at the first stop token (not included) or at max_new."""
    for i, t in enumerate(tokens):
        if t in stop_ids:
            return tokens[:i][:max_new], ("MAX_TOKENS" if i >= max_new else "EOS_TOKEN")
    return tokens[:max_new], "MAX_TOKENS" if len(tokens) >= max_new else "EOS_TOKEN"


def plain_greedy(target: StepModel, prompt: list[int], stop_ids: set[int], max_new: int,
                 clock: Callable[[], float] = time.perf_counter, sync: Callable[[], None] = lambda: None) -> dict:
    """Reference greedy loop with the same cache machinery (one target pass per token)."""
    target.reset()
    sync(); t0 = clock()
    nxt = target.extend(prompt)[-1]
    sync(); ttft = clock() - t0
    out, passes = [nxt], 1
    while out[-1] not in stop_ids and len(out) < max_new:
        out.append(target.extend([out[-1]])[-1])
        passes += 1
    sync(); total = clock() - t0
    toks, reason = _trim_at_stop(out, stop_ids, max_new)
    return {"tokens": toks, "stop_reason": reason, "proposed": 0, "accepted": 0, "target_passes": passes,
            "draft_passes": 0, "ttft": ttft, "total": total}


def speculative_greedy(target: StepModel, proposer: Proposer, prompt: list[int], k: int, stop_ids: set[int],
                       max_new: int, clock: Callable[[], float] = time.perf_counter,
                       sync: Callable[[], None] = lambda: None) -> dict:
    """Greedy speculative decoding. Returns the same record as `plain_greedy` with acceptance counts filled in."""
    if k < 1:
        raise ValueError("k must be >= 1")
    target.reset(); proposer.reset()
    sync(); t0 = clock()
    first = target.extend(prompt)[-1]                      # prefill: yields the first token
    sync(); ttft = clock() - t0
    seq = list(prompt) + [first]                           # last element not yet in the target cache
    n_prompt = len(prompt)
    proposed = accepted = draft_passes = 0
    target_passes = 1
    while (seq[-1] not in stop_ids) and len(seq) - n_prompt < max_new:
        room = max_new - (len(seq) - n_prompt)             # tokens still allowed, bonus included
        draft, dp = proposer.propose(seq, min(k, room - 1)) if room > 1 else ([], 0)
        draft_passes += dp
        base = target.length                               # cache covers seq[:base]; seq[base:] == [last]
        preds = target.extend(seq[base:] + draft)          # one verification pass
        target_passes += 1
        m = 0
        while m < len(draft) and draft[m] == preds[len(seq) - base - 1 + m]:
            m += 1
        new = draft[:m] + [preds[len(seq) - base - 1 + m]]
        proposed += len(draft); accepted += m
        target.truncate(len(seq) + m)                      # keep cache for seq + accepted drafts
        seq.extend(new)
        proposer.rollback(len(seq) - 1)
        # a stop token inside `new` ends the loop on the next check only if it is last; scan explicitly
        for j, t in enumerate(new):
            if t in stop_ids:
                seq = seq[:len(seq) - len(new) + j + 1]
                break
    sync(); total = clock() - t0
    toks, reason = _trim_at_stop(seq[n_prompt:], stop_ids, max_new)
    return {"tokens": toks, "stop_reason": reason, "proposed": proposed, "accepted": accepted,
            "target_passes": target_passes, "draft_passes": draft_passes, "ttft": ttft, "total": total}


# --------------------------------------------------------------------------- metrics

def expected_tokens_per_pass(alpha: float, k: int) -> float:
    """(1 - alpha^(k+1)) / (1 - alpha), the i.i.d.-acceptance model from the Phase 6 background."""
    if alpha >= 1.0:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def problem_record(res: dict, meta: dict, prompt_tokens: int, peak_vram_mb: float, reference: list[int] | None) -> dict:
    n = len(res["tokens"])
    gen_time = max(res["total"] - res["ttft"], 1e-9)
    rec = {**meta, "prompt_tokens": prompt_tokens, "generated_tokens": n, "stop_reason": res["stop_reason"],
           "proposed": res["proposed"], "accepted": res["accepted"], "target_passes": res["target_passes"],
           "draft_passes": res["draft_passes"],
           "alpha": (res["accepted"] / res["proposed"]) if res["proposed"] else None,
           "tokens_per_target_pass": n / res["target_passes"] if res["target_passes"] else None,
           "ttft": round(res["ttft"], 4), "total": round(res["total"], 4),
           "tps": round((n - 1) / gen_time, 2) if n > 1 else 0.0, "peak_vram_mb": round(peak_vram_mb, 1)}
    if reference is not None:
        rec["matches_plain_greedy"] = res["tokens"] == reference
        if not rec["matches_plain_greedy"]:
            rec["first_mismatch"] = first_mismatch(res["tokens"], reference)
    return rec


def first_mismatch(a: list[int], b: list[int]) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def bootstrap_ci(values: list[float], stat: Callable = np.mean, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap CI of `stat` over problems."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    stats = [stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n_boot)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def bootstrap_ratio_ci(num: list[float], den: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap CI of the MICRO ratio sum(num)/sum(den): resample problems with replacement and
    recompute the pooled ratio each time (matches the point estimate, unlike a mean of per-problem ratios)."""
    n_, d_ = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    if len(n_) == 0 or d_.sum() == 0:
        return (float("nan"), float("nan"))
    idx = np.random.default_rng(seed).integers(0, len(n_), (n_boot, len(n_)))
    dens = d_[idx].sum(1)
    ok = dens > 0
    ratios = n_[idx].sum(1)[ok] / dens[ok]
    return float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))


def _pct(vals, q):
    return round(float(np.percentile(vals, q)), 4) if len(vals) else None


def summarize(tasks: list[dict], k: int) -> dict:
    """Aggregate: micro alpha (sum accepted / sum proposed) with a bootstrap CI over problems, tokens per target
    pass, latency percentiles, mismatch count. Works for plain runs too (alpha None)."""
    prop = sum(t["proposed"] for t in tasks); acc = sum(t["accepted"] for t in tasks)
    toks = sum(t["generated_tokens"] for t in tasks); passes = sum(t["target_passes"] for t in tasks)
    totals = [t["total"] for t in tasks]; ttfts = [t["ttft"] for t in tasks]
    tps = [t["tps"] for t in tasks if t["tps"] > 0]
    out = {"n_problems": len(tasks), "proposed": prop, "accepted": acc,
           "alpha": (acc / prop) if prop else None, "tokens_per_target_pass": (toks / passes) if passes else None,
           "avg_generated_tokens": round(toks / len(tasks), 1) if tasks else 0.0,
           "ttft_p50_sec": _pct(ttfts, 50), "latency_p50_sec": _pct(totals, 50), "latency_p95_sec": _pct(totals, 95),
           "latency_mean_sec": round(float(np.mean(totals)), 4) if totals else None,
           "decode_tps_p50": _pct(tps, 50), "decode_tps_mean": round(float(np.mean(tps)), 2) if tps else None,
           "peak_vram_mb": max((t["peak_vram_mb"] for t in tasks), default=0.0)}
    if prop:
        out["alpha_ci95"] = bootstrap_ratio_ci([t["accepted"] for t in tasks], [t["proposed"] for t in tasks])
        out["expected_tokens_per_pass_iid"] = round(expected_tokens_per_pass(out["alpha"], k), 3)
    if any("matches_plain_greedy" in t for t in tasks):
        checked = [t for t in tasks if "matches_plain_greedy" in t]
        out["lossless_checked"] = len(checked)
        out["lossless_mismatches"] = sum(1 for t in checked if not t["matches_plain_greedy"])
    return out


def speedup(spec_tasks: list[dict], plain_tasks: list[dict], seed: int = 0, n_boot: int = 2000) -> dict:
    """Paired (by dataset_index) speed-up of spec vs plain: ratio of mean end-to-end latency and of mean
    decode tok/s, with a paired bootstrap CI over problems. Only problems present in both are used."""
    p = {t["dataset_index"]: t for t in plain_tasks}
    pairs = [(s, p[s["dataset_index"]]) for s in spec_tasks if s["dataset_index"] in p]
    if not pairs:
        return {}
    ps = np.array([q["total"] for _, q in pairs]); ss = np.array([s["total"] for s, _ in pairs])
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(n_boot):
        i = rng.integers(0, len(pairs), len(pairs))
        ratios.append(ps[i].mean() / ss[i].mean())
    return {"n_pairs": len(pairs), "latency_speedup": round(float(ps.mean() / ss.mean()), 4),
            "latency_speedup_ci95": [round(float(np.percentile(ratios, 2.5)), 4), round(float(np.percentile(ratios, 97.5)), 4)]}


def select_subset(fold_idx: list[int], n_problems: int, seed: int = SUBSET_SEED) -> list[int]:
    """Same rule as `eval_ds1000.latency_subset` (seeded sample from the fold, sorted)."""
    import random
    return sorted(random.Random(seed).sample(fold_idx, min(n_problems, len(fold_idx))))


def select_mismatch_indices(rec: dict) -> list[int]:
    """Dataset indices of tasks whose speculative output differed from plain greedy in a previous result record."""
    return [t["dataset_index"] for t in rec["tasks"] if t.get("matches_plain_greedy") is False]


def result_tag(target: str, draft: str | None, k: int, scope: str, draft_4bit: bool = False) -> str:
    """Output file stem (without timestamp/_latest): `<target>__<draft|lookup>_k<k>_<scope>`. The `mismatch` scope
    therefore never collides with the `fold`/`subset` results; a 4-bit draft gets a `-4bit` suffix so it cannot
    overwrite the bf16 draft's result."""
    name = (draft + ("-4bit" if draft_4bit else "")) if draft else "lookup"
    return f"{target}__{name}_k{k}_{scope}"


def _fmt_ci(x, ci, nd=3) -> str:
    return f"{x:.{nd}f} [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]" if x is not None and ci else "n/a"


def _num(x, nd=1, sep=None, y=None) -> str:
    """Format a number (or `x sep y`) with `nd` decimals; n/a if missing (older result files)."""
    if x is None or (sep and y is None):
        return "n/a"
    return f"{x:.{nd}f}" + (f"{sep}{y:.{nd}f}" if sep else "")


def spec_table_lines(recs: list[dict]) -> list[str]:
    """Markdown table for the BENCHMARK.md speculative-decoding section (empty list if there are no records).
    One row per result record (`fold`/`subset` scope), sorted by target, draft, k, scope. Includes decode tok/s p50
    and latency p50/p95 of the speculative runs (P6.2)."""
    rows = []
    for r in recs:
        m, s = r["metadata"], r["summary"]
        if m.get("scope") not in ("fold", "subset") or "spec" not in s:
            continue
        sp, sd_ = s["spec"], s.get("speedup") or {}
        tgt = str(m["target"]).replace(chr(92), "/").split("/")[-1]
        if m.get("draft_mode") == "prompt_lookup" or not m.get("draft"):
            draft = "prompt lookup"
        else:
            draft = m["draft"].split("/")[-1] + (" (4-bit)" if m.get("draft_precision") == "4bit" else "")
        n = sp["n_problems"]
        mism = sp.get("lossless_mismatches")
        rows.append((tgt, draft, m["num_draft"], m["scope"], [
            f"`{tgt}` ({m.get('precision', 'n/a')})", draft, str(m["num_draft"]),
            f"{m['scope']} ({n})", _fmt_ci(sp.get("alpha"), sp.get("alpha_ci95")),
            f"{sp['tokens_per_target_pass']:.2f}",
            _fmt_ci(sd_.get("latency_speedup"), sd_.get("latency_speedup_ci95")),
            _num(sp.get("decode_tps_p50"), 1), _num(sp.get("latency_p50_sec"), 2, "/", sp.get("latency_p95_sec")),
            f"{mism}/{sp.get('lossless_checked', n)}" if mism is not None else "n/a",
            f"{sp['peak_vram_mb'] / 1024:.2f} GB"]))
    if not rows:
        return []
    out = ["| Target | Draft | k | Scope (n) | alpha [95% CI] | Tokens / target pass | Latency speed-up [95% CI] "
           "| Decode tok/s p50 | Latency p50 / p95 (s) | Lossless mismatches | Peak VRAM |",
           "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
    out += ["| " + " | ".join(r[4]) + " |" for r in sorted(rows, key=lambda r: r[:4])]
    return out


def rescore_summary(rows: list[dict]) -> dict:
    """rows: [{dataset_index, plain_passed, spec_passed}, ...] for problems whose texts differ. Returns the table
    (counts, flips, exact two-sided McNemar p on the discordant pairs)."""
    from modelquant.stats import mcnemar_exact
    only_plain = [r["dataset_index"] for r in rows if r["plain_passed"] and not r["spec_passed"]]
    only_spec = [r["dataset_index"] for r in rows if r["spec_passed"] and not r["plain_passed"]]
    return {"n_mismatched": len(rows), "plain_pass": sum(bool(r["plain_passed"]) for r in rows),
            "spec_pass": sum(bool(r["spec_passed"]) for r in rows),
            "flipped": len(only_plain) + len(only_spec), "only_plain_pass": only_plain, "only_spec_pass": only_spec,
            "mcnemar_p": mcnemar_exact(len(only_plain), len(only_spec))}


def rescore_tasks(tasks: list[dict], rows_by_index: dict, score: Callable[[list, list[dict]], None]) -> dict:
    """Run the normal DS-1000 tests on `plain_text` and `spec_text` of every task whose two texts differ.
    `score(dataset_rows, task_dicts)` must set `passed` on each task dict from its `raw_output` (e.g. a wrapper
    around eval_ds1000.score_rows). Tasks with identical texts share one verdict by construction and are skipped."""
    diff = [t for t in tasks if "plain_text" in t and "spec_text" in t and t["plain_text"] != t["spec_text"]]
    n_with_text = sum("plain_text" in t and "spec_text" in t for t in tasks)
    rows = [rows_by_index[t["dataset_index"]] for t in diff]
    mk = lambda key: [{"problem_index": i + 1, "library": t["library"], "problem_id": t["problem_id"],
                       "raw_output": t[key]} for i, t in enumerate(diff)]
    plain, spec = mk("plain_text"), mk("spec_text")
    if diff:
        score(rows, plain)
        score(rows, spec)
    table = rescore_summary([{"dataset_index": t["dataset_index"], "plain_passed": p["passed"], "spec_passed": s["passed"]}
                             for t, p, s in zip(diff, plain, spec)])
    table["n_tasks_with_text"] = n_with_text
    table["n_identical_text"] = n_with_text - len(diff)
    table["details"] = [{"dataset_index": t["dataset_index"], "first_mismatch": t.get("first_mismatch"),
                         "plain_passed": p["passed"], "spec_passed": s["passed"],
                         "plain_status": p.get("status"), "spec_status": s.get("status")}
                        for t, p, s in zip(diff, plain, spec)]
    return table


REQUIRED_RECORD_KEYS = ("schema_version", "metadata", "summary", "tasks")


def build_record(metadata: dict, tasks: list[dict], k: int, plain_tasks: list[dict] | None = None) -> dict:
    """Result JSON. `metadata` should already hold provenance, draft/target names, k, mode, subset, precision."""
    summary = {"spec": summarize(tasks, k)}
    if plain_tasks:
        summary["plain"] = summarize(plain_tasks, k)
        summary["speedup"] = speedup(tasks, plain_tasks)
    return {"schema_version": SCHEMA_VERSION, "metadata": {"mode": "spec_decode", **metadata}, "summary": summary,
            "tasks": tasks}


def validate_record(rec: dict) -> None:
    missing = [k for k in REQUIRED_RECORD_KEYS if k not in rec]
    if missing:
        raise ValueError(f"spec-decode record missing keys: {missing}")
    for t in rec["tasks"]:
        for key in ("dataset_index", "proposed", "accepted", "target_passes", "generated_tokens", "ttft", "total"):
            if key not in t:
                raise ValueError(f"task record missing {key}")
        if t["accepted"] > t["proposed"]:
            raise ValueError("accepted > proposed")


# --------------------------------------------------------------------------- HF wrapper (torch, lazy)

def _split_output(out):
    """(logits, cache) from a ModelOutput-like object OR a tuple/list (Unsloth's patched forward returns
    (logits, past_key_values, ...) even when return_dict=True is requested)."""
    if isinstance(out, (tuple, list)):
        return out[0], (out[1] if len(out) > 1 else None)
    return out.logits, getattr(out, "past_key_values", None)


def _crop_cache(cache, length: int):
    """Roll a KV cache back to `length` tokens. DynamicCache-like (has `crop`): in place. Legacy tuple of
    per-layer (key, value[, ...]) tensors shaped [batch, heads, seq, dim]: returns a new tuple of sliced views."""
    if cache is None:
        return None
    if hasattr(cache, "crop"):
        cache.crop(length)
        return cache
    return tuple(tuple(t[..., :length, :] if hasattr(t, "shape") and len(t.shape) >= 3 else t for t in layer)
                 for layer in cache)


class HFStepModel:
    """StepModel over a HF causal LM, greedy argmax on the logits. Cache is whatever the model returns
    (DynamicCache for stock HF, legacy tuple for Unsloth's fast path) and is passed back unchanged; the first call
    passes no cache so the model creates its own type."""

    def __init__(self, model, device="cuda"):
        self.model, self.device, self.cache, self.length = model, device, None, 0

    def reset(self):
        self.cache, self.length = None, 0

    def extend(self, tokens):
        import torch
        ids = torch.tensor([tokens], device=self.device)
        pos = torch.arange(self.length, self.length + len(tokens), device=self.device).unsqueeze(0)
        kw = {"past_key_values": self.cache} if self.cache is not None else {}
        with torch.no_grad():
            out = self.model(input_ids=ids, position_ids=pos, use_cache=True, return_dict=True, **kw)
        logits, cache = _split_output(out)
        if cache is None:
            raise RuntimeError("model returned no KV cache (use_cache not honoured)")
        if logits.shape[1] != len(tokens):
            raise RuntimeError(f"expected logits for all {len(tokens)} fed positions, got {logits.shape[1]}")
        self.cache = cache
        self.length += len(tokens)
        return logits[0].argmax(-1).tolist()

    def truncate(self, length):
        self.cache = _crop_cache(self.cache, length)
        self.length = length
