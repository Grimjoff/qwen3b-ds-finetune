from eval_general import infer_base


def _cfg(root, name, base):
    d = root / name
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(f"run_name: {name}\nbase_model: {base}\nseed: 42\n", encoding="utf-8")


def test_config_base_model(tmp_path):
    _cfg(tmp_path, "r1", "unsloth/Qwen2.5-3B-Instruct")
    _cfg(tmp_path, "r3", "unsloth/Qwen2.5-Coder-3B-Instruct")
    assert infer_base({"tag": "r1", "model": "models\\r1"}, tmp_path) == "Qwen2.5-3B-Instruct"
    assert infer_base({"tag": "r3", "model": "models/r3"}, tmp_path) == "Qwen2.5-Coder-3B-Instruct"


def test_legacy_mapping(tmp_path):
    assert infer_base({"tag": "Instruct_Aligned", "model": ".\\Instruct_Aligned\\"}, tmp_path) == "Qwen2.5-3B-Instruct"
    assert infer_base({"tag": "Instruct_Baseline", "model": "./models/Instruct_Baseline"}, tmp_path) == "Qwen2.5-3B-Instruct"


def test_base_and_unknown_are_unpaired(tmp_path):
    assert infer_base({"tag": "Qwen2.5-3B-Instruct", "model": "unsloth/Qwen2.5-3B-Instruct"}, tmp_path) is None
    assert infer_base({"tag": "mystery", "model": "models/mystery"}, tmp_path) is None
