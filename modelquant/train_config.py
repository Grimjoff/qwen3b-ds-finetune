"""YAML run configs for `train.py` (P2.2): defaults, validation, naming, overrides. CPU only."""
import copy
import re
from pathlib import Path

import yaml

from modelquant.data_options import validate_options
from modelquant.ds1000_common import TARGET_STYLES
from modelquant.train_data import GENERIC_SYSTEM_VARIANTS, SOURCES

DEFAULTS = {
    "run_name": None,                     # <method>-<data>-<targets>-<base>-s<seed>, e.g. sft-mix-raw-q3b-s42
    "base_model": "unsloth/Qwen2.5-3B-Instruct",
    "seed": 42,
    "max_seq_length": 2048,
    "keep_merged": False,                 # keep models/<run> after train (+ --eval); default: adapter-only storage
    "data": {
        "sources": ["ds1000", "generic_curated"],
        "fold": "A",
        "dataset_path": "./processed_ml_dataset",
        "generic_system_prompt": "legacy",
        "target_style": "raw",             # P2.7: raw | inline (DS-1000 `def g` wrapper unwrapped)
        "decontaminate": True,             # P1.7: drop generic rows overlapping the eval fold (13-gram / long-line)
        "rft_path": None,                  # P2.4: rft_train.jsonl from scripts/rft_build.py (source `rft`)
        "repeat": {},                      # P2.3: {source: k} repeat a source's rows k times (e.g. {ds1000: 3})
        "exclude_libraries": [],           # P2.10: drop ds1000/rft rows of these libraries (held-out arm)
        "drop_random_like": [],            # P2.10: size-matched control, see modelquant/data_options.py
        "validation": False,               # P2.8: hold out the frozen validation subset of fold A (needs fold A)
    },
    "lora": {"r": 16, "alpha": 16, "dropout": 0.0,
             "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
    "train": {"epochs": 2, "lr": 1e-4, "batch_size": 2, "grad_accum": 4, "warmup_steps": 25,
              "weight_decay": 0.01, "scheduler": "cosine", "logging_steps": 10, "response_only": True,
              "evals_per_epoch": 2},       # P2.8: eval_loss on the validation subset (only if data.validation)
}
RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def validate(cfg: dict) -> dict:
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    if not isinstance(cfg.get("keep_merged"), bool):
        raise ValueError("keep_merged must be true or false")
    name = cfg.get("run_name")
    if not name or not RUN_NAME_RE.match(str(name)):
        raise ValueError(f"run_name missing or not a plain name: {name!r}")
    d = cfg["data"]
    if not d["sources"] or any(s not in SOURCES for s in d["sources"]):
        raise ValueError(f"data.sources must be a non-empty subset of {SOURCES}")
    if d["fold"] not in ("A", "B"):
        raise ValueError("data.fold must be A or B")
    if d["generic_system_prompt"] not in GENERIC_SYSTEM_VARIANTS:
        raise ValueError(f"data.generic_system_prompt must be one of {GENERIC_SYSTEM_VARIANTS}")
    if d["target_style"] not in TARGET_STYLES:
        raise ValueError(f"data.target_style must be one of {TARGET_STYLES}")
    if "rft" in d["sources"] and not d["rft_path"]:
        raise ValueError("source `rft` needs data.rft_path")
    if d["validation"] and (d["fold"] != "A" or not {"ds1000", "rft"} & set(d["sources"])):
        raise ValueError("data.validation needs fold A and the ds1000 or rft source")
    validate_options(d)
    if not cfg["train"]["response_only"]:
        raise ValueError("train.response_only=false is not supported: P2.2 always trains on responses only")
    return cfg


def load_config(path, overrides: dict | None = None) -> dict:
    """Load YAML, fill defaults, apply (nested) overrides, validate. `run_name` defaults to the file stem."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw.setdefault("run_name", path.stem)
    return validate(_merge(_merge(DEFAULTS, raw), overrides or {}))


def run_paths(cfg: dict) -> dict:
    n = cfg["run_name"]
    return {"run_dir": Path("runs") / n, "model": Path("models") / n, "adapter": Path("adapters") / n}
