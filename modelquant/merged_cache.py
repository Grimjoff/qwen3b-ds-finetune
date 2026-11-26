"""Adapter-only storage: rebuild the merged 16-bit model from `adapters/<run>` on demand (CPU-importable).

Fine-tunes keep only their LoRA adapter. Eval scripts call `resolve_for_load(path)` (via `eval_ds1000.load_model`):
if `models/<run>` is missing but `adapters/<run>` exists, the merge is redone EXACTLY like train.py
(`merge_adapter`) into `models/_tmp_<run>` and deleted again at process exit unless kept.
torch/unsloth are imported lazily so tests can import this module without a GPU stack.
"""
import atexit
import hashlib
import json
import os
import shutil
from pathlib import Path

import yaml

DEFAULT_MAX_SEQ_LENGTH = 2048
KEEP_ENV = "MODELQUANT_KEEP_MERGED"


def _split(run_or_path, root=None):
    """-> (name, root, models_dir) for a `models/<run>` path (any prefix) or a bare run name; else (None, ...)."""
    p = Path(str(run_or_path))
    if p.parent.name == "models" or str(p.parent) == ".":
        r = Path(root) if root else (p.parent.parent if p.parent.name == "models" else Path("."))
        return p.name, r, r / "models"
    return None, Path(root) if root else Path("."), None


def max_seq_length_for(run: str, root=Path(".")) -> int:
    cfg = Path(root) / "runs" / run / "config.yaml"
    if cfg.exists():
        return int((yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}).get("max_seq_length", DEFAULT_MAX_SEQ_LENGTH))
    return DEFAULT_MAX_SEQ_LENGTH


def merge_adapter(adapter_dir, out_dir, max_seq_length: int) -> None:
    """The single merge path used by train.py and the rebuild: 4-bit reload of the adapter, merged_16bit save."""
    import gc
    from unsloth import FastLanguageModel
    import torch
    model, tok = FastLanguageModel.from_pretrained(
        model_name=str(adapter_dir), max_seq_length=max_seq_length, load_in_4bit=True)
    model.save_pretrained_merged(str(out_dir), tok, save_method="merged_16bit")
    del model
    gc.collect()
    torch.cuda.empty_cache()


def _rm(path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def ensure_merged(run_or_path, keep: bool = False, root=None, merge_fn=None):
    """-> (model_path, cleanup). Existing `models/<run>` is used as is (cleanup is a no-op); otherwise rebuilt
    from `adapters/<run>` into `models/_tmp_<run>`; cleanup deletes that unless `keep` / $MODELQUANT_KEEP_MERGED."""
    name, r, models = _split(run_or_path, root)
    if name is None:
        raise FileNotFoundError(f"not a models/<run> path or run name: {run_or_path}")
    existing = models / name
    if existing.exists():
        return existing, lambda: None
    adapter = r / "adapters" / name
    if not adapter.exists():
        raise FileNotFoundError(f"neither {existing} nor {adapter} exists")
    tmp = models / f"_tmp_{name}"
    _rm(tmp)
    (merge_fn or merge_adapter)(adapter, tmp, max_seq_length_for(name, r))
    keep = keep or bool(os.environ.get(KEEP_ENV))
    return tmp, (lambda: None) if keep else (lambda: _rm(tmp))


def resolve_for_load(model_path: str, root=None, merge_fn=None) -> str:
    """Pass-through for HF names and existing paths; rebuild + cleanup-at-exit for a missing models/<run>."""
    p = Path(model_path)
    if p.exists() or p.parent.name != "models":
        return model_path
    r = Path(root) if root else p.parent.parent
    if not (r / "adapters" / p.name).exists():
        return model_path
    path, cleanup = ensure_merged(model_path, root=root, merge_fn=merge_fn)
    atexit.register(cleanup)
    return str(path)


def fingerprint(model_dir) -> dict:
    """sha256 of every *.safetensors (and config.json) in `model_dir`, keyed by file name."""
    d = Path(model_dir)
    out = {}
    for f in sorted(list(d.glob("*.safetensors")) + [d / "config.json"]):
        if not f.exists():
            continue
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        out[f.name] = h.hexdigest()
    return out


def write_fingerprint(model_dir, path) -> dict:
    fp = fingerprint(model_dir)
    Path(path).write_text(json.dumps(fp, indent=2, sort_keys=True), encoding="utf-8")
    return fp


def compare(a: dict, b: dict) -> list[str]:
    """Human-readable differences between two fingerprints (empty list = identical)."""
    diffs = [f"{k}: only in one side" for k in sorted(set(a) ^ set(b))]
    diffs += [f"{k}: sha256 differs" for k in sorted(set(a) & set(b)) if a[k] != b[k]]
    return diffs


def verify(model_dir, sha_json) -> list[str]:
    return compare(fingerprint(model_dir), json.loads(Path(sha_json).read_text(encoding="utf-8")))
