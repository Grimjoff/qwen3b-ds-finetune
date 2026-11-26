"""Training-data construction for `train.py` (P2.2). CPU only; heavy imports (datasets) are lazy.

A run config (YAML, see `configs/`) lists `data.sources`; each source contributes ChatML training texts:
- `ds1000`: DS-1000 problems of `data.fold`, built by `build_ds1000_example` (single source of truth for prompts).
- `generic_curated`: `processed_ml_dataset` rows passing the keyword/ast filter, cleaned of prose. The system
  prompt is `data.generic_system_prompt`: `legacy` (what `train_aligned.py` used, kept for reproduction),
  `ds1000` (the DS-1000 `SYSTEM_PROMPT`) or `none`.
- `generic_raw`: `processed_ml_dataset` rows unchanged (what `train_baseline.py` used).
- `rft` (P2.4): passing self-sampled solutions from `data.rft_path` (`scripts/rft_build.py`); replaces `ds1000` in R4.
Everything is shuffled with the run seed.
"""
import ast
import random
import re
import textwrap

from modelquant.data_options import apply_options

LEGACY_GENERIC_SYSTEM = ("You are an expert Python data science assistant. "
                         "Output only executable Python code.")
KEYWORDS = ["pandas", "pd.", "numpy", "np.", "sklearn", "scikit-learn"]
SOURCES = ("ds1000", "generic_curated", "generic_raw", "rft")
GENERIC_SYSTEM_VARIANTS = ("legacy", "ds1000", "none")
_PROSE_PREFIXES = ("here is", "here's", "sure", "certainly", "in this code", "this code",
                   "hope this", "explanation:", "note:", "output:")


def clean_code_solution(text: str) -> str:
    """Cleans markdown fences, stray backticks, <code> tags, and conversational prose."""
    md_match = re.search(r"```(?:python)?\s*(.*?)\s*```", text, re.DOTALL)
    if md_match:
        text = md_match.group(1)
    text = re.sub(r"^\s*```(?:python)?\s*", "", text)
    text = re.sub(r"\s*```\s*$", "", text)
    text = re.sub(r"</?code>", "", text)
    kept = [l for l in text.split("\n") if not l.strip().lower().startswith(_PROSE_PREFIXES)]
    return textwrap.dedent("\n".join(kept).strip()).strip()


def _generic_system(variant: str) -> str | None:
    if variant == "legacy":
        return LEGACY_GENERIC_SYSTEM
    if variant == "ds1000":
        from modelquant.ds1000_common import SYSTEM_PROMPT
        return SYSTEM_PROMPT
    if variant == "none":
        return None
    raise ValueError(f"generic_system_prompt must be one of {GENERIC_SYSTEM_VARIANTS}, got {variant!r}")


def curate_generic_texts(raw_texts: list[str], system_variant: str = "legacy") -> list[str]:
    """Filter + clean ChatML rows of `processed_ml_dataset` (logic of the old `train_aligned.curate_dataset`)."""
    system = _generic_system(system_variant)
    head = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
    out = []
    for raw in raw_texts:
        u = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", raw, re.DOTALL)
        a = re.search(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", raw, re.DOTALL)
        if not u or not a:
            continue
        user, asst = u.group(1).strip(), a.group(1).strip()
        if not any(k in (user + " " + asst).lower() for k in KEYWORDS):
            continue
        code = clean_code_solution(asst)
        if not code:
            continue
        try:
            ast.parse(code)
        except Exception:
            continue
        out.append(f"{head}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{code}<|im_end|>")
    return out


def build_texts(data_cfg: dict, seed: int) -> tuple[list[str], dict[str, int]]:
    """Return (shuffled training texts, per-source counts) for a config's `data` section."""
    sources = data_cfg.get("sources") or []
    if not sources or any(s not in SOURCES for s in sources):
        raise ValueError(f"data.sources must be a non-empty subset of {SOURCES}, got {sources}")
    counts, texts = {}, []
    generic_rows = None
    if any(s.startswith("generic") for s in sources):
        from datasets import load_from_disk
        generic_rows = [r["text"] for r in load_from_disk(data_cfg.get("dataset_path", "./processed_ml_dataset"))]
    if generic_rows is not None and data_cfg.get("decontaminate", True):
        # P1.7: drop generic rows that overlap the evaluation fold (the fold we do not train on).
        from modelquant.contamination import contaminated_rows
        from modelquant.splits import other_fold
        bad = set(contaminated_rows(generic_rows, other_fold(data_cfg.get("fold", "A"))))
        generic_rows = [t for k, t in enumerate(generic_rows) if k not in bad]
        counts["generic_dropped_contaminated"] = len(bad)
    dropped = counts.pop("generic_dropped_contaminated", None)
    for src in sources:
        libs = None   # library per row, only for sources derived from DS-1000
        if src == "ds1000":
            from datasets import load_dataset
            from modelquant.ds1000_common import build_ds1000_example
            from modelquant.splits import train_indices
            ds = load_dataset("xlangai/DS-1000", split="test").select(
                train_indices(data_cfg.get("fold", "A"), data_cfg.get("validation", False)))
            part = [build_ds1000_example(r, data_cfg.get("target_style", "raw")) for r in ds]
            libs = [r["metadata"]["library"] for r in ds]
        elif src == "rft":
            from modelquant.rft import rft_texts
            from modelquant.splits import train_indices
            from modelquant.rft import read_jsonl
            part = rft_texts(data_cfg["rft_path"], train_indices(data_cfg.get("fold", "A"), data_cfg.get("validation", False)))
            libs = [r["library"] for r in read_jsonl(data_cfg["rft_path"])]
        elif src == "generic_curated":
            part = curate_generic_texts(generic_rows, data_cfg.get("generic_system_prompt", "legacy"))
        else:
            part = list(generic_rows)
        part, opt_stats = apply_options(part, libs, src, data_cfg, seed)   # P2.3/P2.10 row options (no-op by default)
        counts[src] = len(part)
        counts.update({f"_{src}_{k}": v for k, v in opt_stats.items()})    # metadata, excluded from row totals
        texts += part
    if dropped is not None:
        counts["_dropped_contaminated"] = dropped   # metadata, not a source: excluded from row totals by callers
    random.Random(seed).shuffle(texts)
    return texts, counts


def build_val_texts(data_cfg: dict) -> list[str]:
    """P2.8: ChatML texts of the frozen validation subset (same target style as training), for eval loss.
    Empty when `data.validation` is off."""
    if not data_cfg.get("validation", False):
        return []
    from datasets import load_dataset
    from modelquant.ds1000_common import build_ds1000_example
    from modelquant.splits import load_validation
    ds = load_dataset("xlangai/DS-1000", split="test").select(load_validation())
    return [build_ds1000_example(r, data_cfg.get("target_style", "raw")) for r in ds]
