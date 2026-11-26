import json

import pytest

from modelquant import merged_cache as mc


def _fake_merge(adapter, out, msl):
    out.mkdir(parents=True)
    (out / "model-00001.safetensors").write_bytes(b"w" + str(msl).encode())
    (out / "config.json").write_text("{}")


def test_existing_model_used(tmp_path):
    (tmp_path / "models" / "r1").mkdir(parents=True)
    p, cleanup = mc.ensure_merged(str(tmp_path / "models" / "r1"))
    assert p == tmp_path / "models" / "r1"
    cleanup()
    assert p.exists()


def test_rebuild_from_adapter_and_cleanup(tmp_path):
    (tmp_path / "adapters" / "r1").mkdir(parents=True)
    (tmp_path / "models").mkdir()
    (tmp_path / "runs" / "r1").mkdir(parents=True)
    (tmp_path / "runs" / "r1" / "config.yaml").write_text("max_seq_length: 1234\n")
    p, cleanup = mc.ensure_merged(str(tmp_path / "models" / "r1"), merge_fn=_fake_merge)
    assert p.name == "_tmp_r1" and (p / "model-00001.safetensors").read_bytes() == b"w1234"
    cleanup()
    assert not p.exists()


def test_keep_flag_and_env(tmp_path, monkeypatch):
    (tmp_path / "adapters" / "r1").mkdir(parents=True)
    p, cleanup = mc.ensure_merged(str(tmp_path / "models" / "r1"), keep=True, merge_fn=_fake_merge)
    cleanup()
    assert p.exists()
    monkeypatch.setenv(mc.KEEP_ENV, "1")
    p, cleanup = mc.ensure_merged(str(tmp_path / "models" / "r1"), merge_fn=_fake_merge)
    cleanup()
    assert p.exists() and mc.max_seq_length_for("nope", tmp_path) == 2048


def test_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        mc.ensure_merged(str(tmp_path / "models" / "zzz"))


def test_resolve_passthrough(tmp_path):
    assert mc.resolve_for_load("unsloth/Qwen2.5-3B-Instruct") == "unsloth/Qwen2.5-3B-Instruct"
    missing = str(tmp_path / "models" / "x")
    assert mc.resolve_for_load(missing) == missing  # no adapter: left for the loader to fail on


def test_fingerprint_verify(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "a.safetensors").write_bytes(b"1")
    (d / "config.json").write_text("{}")
    (d / "tokenizer.json").write_text("ignored")
    fp = mc.write_fingerprint(d, tmp_path / "sha.json")
    assert set(fp) == {"a.safetensors", "config.json"}
    assert json.loads((tmp_path / "sha.json").read_text()) == fp
    assert mc.verify(d, tmp_path / "sha.json") == []
    (d / "a.safetensors").write_bytes(b"2")
    assert mc.verify(d, tmp_path / "sha.json") == ["a.safetensors: sha256 differs"]
    (d / "b.safetensors").write_bytes(b"3")
    assert any("b.safetensors" in x for x in mc.verify(d, tmp_path / "sha.json"))
