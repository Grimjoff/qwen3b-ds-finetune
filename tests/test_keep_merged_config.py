"""keep_merged config key (adapter-only storage)."""
import pytest

from modelquant import train_config as tc


def _cfg(tmp_path, text):
    p = tmp_path / "x.yaml"
    p.write_text(text)
    return tc.load_config(p)


def test_default_false(tmp_path):
    assert _cfg(tmp_path, "seed: 1\n")["keep_merged"] is False


def test_true_and_override(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text("keep_merged: true\n")
    assert tc.load_config(p)["keep_merged"] is True
    assert tc.load_config(p, {"keep_merged": False})["keep_merged"] is False


def test_rejects_non_bool(tmp_path):
    with pytest.raises(ValueError, match="keep_merged"):
        _cfg(tmp_path, "keep_merged: maybe\n")
