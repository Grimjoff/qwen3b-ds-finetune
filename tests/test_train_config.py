"""CPU tests for the train.py config/data layer (P2.2)."""
import re
from pathlib import Path

import pytest

from modelquant.train_config import load_config, run_paths
from modelquant.train_data import LEGACY_GENERIC_SYSTEM, curate_generic_texts

ROOT = Path(__file__).resolve().parent.parent


def _chat(user, asst):
    return f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{asst}<|im_end|>"


def test_shipped_configs_validate():
    for p in (ROOT / "configs").glob("*.yaml"):
        cfg = load_config(p)
        assert cfg["run_name"] == p.stem
        assert re.match(r"^(sft|rft|repro)-", cfg["run_name"])


def test_r1_config_matches_old_aligned_recipe():
    cfg = load_config(ROOT / "configs" / "sft-mix-raw-q3b-s42.yaml")
    assert cfg["data"]["sources"] == ["ds1000", "generic_curated"] and cfg["data"]["fold"] == "A"
    assert cfg["data"]["generic_system_prompt"] == "legacy"
    t = cfg["train"]
    assert (t["epochs"], t["lr"], t["batch_size"], t["grad_accum"], t["warmup_steps"]) == (2, 1e-4, 2, 4, 25)
    assert (cfg["lora"]["r"], cfg["lora"]["alpha"], cfg["seed"], cfg["max_seq_length"]) == (16, 16, 42, 2048)


def test_overrides_and_validation(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text("data:\n  sources: [ds1000]\n", encoding="utf-8")
    cfg = load_config(p, {"train": {"epochs": 3}})
    assert cfg["train"]["epochs"] == 3 and cfg["train"]["lr"] == 1e-4 and cfg["run_name"] == "x"
    with pytest.raises(ValueError):
        load_config(p, {"data": {"sources": ["nope"]}})
    with pytest.raises(ValueError):
        load_config(p, {"train": {"response_only": False}})
    with pytest.raises(ValueError):
        load_config(p, {"bogus": 1})
    assert run_paths(cfg)["model"] == Path("models") / "x"


def test_parse_overrides():
    import train
    assert train.parse_overrides(["train.epochs=3", "data.fold=B"]) == {"train": {"epochs": 3}, "data": {"fold": "B"}}


def test_curate_generic_filters_and_system_variants():
    rows = [
        _chat("Sum a column in pandas", "```python\nimport pandas as pd\ndf.a.sum()\n```\nHere is why."),
        _chat("Tell me a joke", "print('no data science keyword')"),
        _chat("numpy broken", "np.array([1,"),            # syntax error -> dropped
        "not chatml",
    ]
    legacy = curate_generic_texts(rows, "legacy")
    assert len(legacy) == 1
    assert legacy[0].startswith(f"<|im_start|>system\n{LEGACY_GENERIC_SYSTEM}<|im_end|>")
    assert "```" not in legacy[0] and legacy[0].endswith("df.a.sum()<|im_end|>")
    assert curate_generic_texts(rows, "none")[0].startswith("<|im_start|>user")
    from modelquant.ds1000_common import SYSTEM_PROMPT
    assert SYSTEM_PROMPT in curate_generic_texts(rows, "ds1000")[0]


def test_validation_flag_and_r1_r2_use_it(tmp_path):
    for n in ("sft-mix-raw-q3b-s42", "sft-mix-inline-q3b-s42"):
        assert load_config(ROOT / "configs" / f"{n}.yaml")["data"]["validation"] is True
    p = tmp_path / "x.yaml"
    p.write_text("data:\n  sources: [ds1000]\n", encoding="utf-8")
    assert load_config(p)["data"]["validation"] is False
    with pytest.raises(ValueError):
        load_config(p, {"data": {"validation": True, "fold": "B"}})
    with pytest.raises(ValueError):
        load_config(p, {"data": {"validation": True, "sources": ["generic_raw"]}})


def test_c3b_configs_differ_from_q3b_only_in_name_and_base():
    """R3 (P2.9): the Coder-3B runs must be the Gate A recipe with nothing else changed."""
    for style in ("raw", "inline"):
        q = load_config(ROOT / "configs" / f"sft-mix-{style}-q3b-s42.yaml")
        c = load_config(ROOT / "configs" / f"sft-mix-{style}-c3b-s42.yaml")
        assert c["base_model"] == "unsloth/Qwen2.5-Coder-3B-Instruct"
        assert c["data"]["target_style"] == style
        for cfg in (q, c):
            cfg.pop("run_name"), cfg.pop("base_model")
        assert q == c
