"""CPU tests for scripts/make_configs.py (P2.3 / P2.10 config rendering)."""
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import make_configs as mc  # noqa: E402

from modelquant.train_config import DEFAULTS, load_config  # noqa: E402

PATCHED = "exclude_libraries" in DEFAULTS["data"]
ARGS = ["--base", "c3b", "--style", "inline"]


def _mix(method, base="c3b", style="inline"):
    p = mc.source_config_path(method, base, style)
    return yaml.safe_load(p.read_text(encoding="utf-8")), p


@pytest.mark.parametrize("method", ["sft", "rft"])
def test_arms_keep_everything_but_data_and_name(method):
    mix, _ = _mix(method)
    for arm in mc.ARMS:
        out = mc.derive(mix, arm, method, "c3b", "inline")
        assert out["base_model"] == mix["base_model"] and out["seed"] == 42
        for k in ("lora", "train", "max_seq_length"):
            assert out.get(k) == mix.get(k)
        assert out["data"]["fold"] == mix["data"]["fold"]
        assert out["data"]["generic_system_prompt"] == mix["data"]["generic_system_prompt"]
        assert out["data"]["target_style"] == "inline"


def test_names_and_arm_content():
    mix, _ = _mix("sft")
    ds = mc.derive(mix, "ds", "sft", "c3b", "inline")
    assert ds["run_name"] == "sft-ds-inline-c3b-s42" and ds["data"]["sources"] == ["ds1000"]
    assert mc.derive(mix, "dsx3", "sft", "c3b", "inline")["data"]["repeat"] == {"ds1000": 3}
    g = mc.derive(mix, "generic", "sft", "c3b", "inline")
    assert g["run_name"] == "sft-generic-c3b-s42" and g["data"]["sources"] == ["generic_curated"]
    assert g["data"]["validation"] is False
    n = mc.derive(mix, "nonumpy", "sft", "c3b", "inline", data="mix")
    assert n["run_name"] == "sft-mix-nonumpy-inline-c3b-s42" and n["data"]["exclude_libraries"] == ["Numpy"]
    s = mc.derive(mix, "sizematched", "sft", "c3b", "inline", data="ds")
    assert s["run_name"] == "sft-ds-sizematched-inline-c3b-s42" and s["data"]["drop_random_like"] == ["Numpy"]
    assert s["data"]["sources"] == ["ds1000"]
    sd = mc.derive(mix, "seed", "sft", "c3b", "inline", seed=1)
    assert sd["run_name"] == "sft-mix-inline-c3b-s1" and sd["seed"] == 1 and sd["data"] == mix["data"]


def test_rft_arms_use_rft_source_and_style():
    mix, _ = _mix("rft")
    ds = mc.derive(mix, "ds", "rft", "c3b", "inline")
    assert ds["run_name"] == "rft-ds-c3b-s42" and ds["data"]["sources"] == ["rft"]
    assert ds["data"]["rft_path"] == mix["data"]["rft_path"]
    assert mc.derive(mix, "dsx3", "rft", "c3b", "inline")["data"]["repeat"] == {"rft": 3}
    assert "rft_path" not in mc.derive(mix, "generic", "rft", "c3b", "inline")["data"]


def test_needs_patch_detection():
    mix, _ = _mix("sft")
    assert mc.needs_patch(mc.derive(mix, "ds", "sft", "c3b", "inline")) == []
    assert mc.needs_patch(mc.derive(mix, "nonumpy", "sft", "c3b", "inline")) == [mc.P23]
    rmix, _ = _mix("rft")
    assert mc.needs_patch(mc.derive(rmix, "nonumpy", "rft", "c3b", "inline")) == [mc.P24, mc.P23]


def test_cli_refuses_unpatched_arm_and_never_overwrites(tmp_path):
    if not PATCHED:
        assert mc.main(["--method", "sft", *ARGS, "--run", "R10", "--out", str(tmp_path)]) == 2
        assert not list(tmp_path.iterdir())
    assert mc.main(["--method", "sft", *ARGS, "--run", "R5", "--out", str(tmp_path)]) == 0
    assert load_config(tmp_path / "sft-ds-inline-c3b-s42.yaml")["data"]["sources"] == ["ds1000"]
    assert mc.main(["--method", "sft", *ARGS, "--run", "R5", "--out", str(tmp_path)]) == 2


@pytest.mark.skipif(not PATCHED, reason="needs p2.4 + p2.3 patches applied")
def test_all_arms_validate_when_patched(tmp_path):
    for method in ("sft", "rft"):
        out = tmp_path / method
        assert mc.main(["--method", method, *ARGS, "--run", "R5", "R6", "R10", "R11", "--out", str(out)]) == 0
        files = list(out.glob("*.yaml"))
        assert len(files) == 5
        for f in files:
            assert load_config(f)["run_name"] == f.stem


def test_dsonlyx3_is_ds_rows_x3_without_generic():
    mix, _ = _mix("sft")
    out = mc.derive(mix, "dsonlyx3", "sft", "c3b", "inline")
    assert out["run_name"] == "sft-dsonlyx3-inline-c3b-s42"
    assert out["data"]["sources"] == ["ds1000"] and out["data"]["repeat"] == {"ds1000": 3}
