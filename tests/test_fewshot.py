import pytest

from modelquant.ds1000_common import SYSTEM_PROMPT, build_ds1000_example, build_ds1000_prompt, select_shots
from modelquant.splits import fold_indices, family_key

ROW = {"prompt": "Problem text.\nA:\n<code>\nimport pandas as pd\nresult = ... # put solution in this variable\nBEGIN SOLUTION\n<code>\n",
       "reference_code": "result = 1\n", "metadata": {"library": "Pandas", "perturbation_origin_id": 1}}


def _rows(n=30):
    libs = ["Pandas", "Numpy", "Matplotlib"]
    return [{**ROW, "metadata": {"library": libs[i % 3], "perturbation_origin_id": i}} for i in range(n)]


def test_no_shots_prompt_unchanged():
    assert build_ds1000_prompt(ROW["prompt"]) == build_ds1000_prompt(ROW["prompt"], shots=[])
    assert build_ds1000_prompt(ROW["prompt"]).startswith(f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user")


def test_shot_prompt_is_multiturn_and_ends_with_assistant_turn():
    shot = {**ROW, "reference_code": "result = 42\n"}
    p = build_ds1000_prompt(ROW["prompt"], shots=[shot])
    assert p.count("<|im_start|>user") == 2 and p.count("<|im_start|>assistant") == 2
    assert "result = 42<|im_end|>" in p
    assert p.endswith("<|im_start|>assistant\n")
    # the shot turn equals the training example format
    assert build_ds1000_example(shot).split("<|im_start|>user", 1)[1] in p


def test_select_shots_deterministic_distinct():
    rows = _rows()
    a, b = select_shots(rows, 3, seed=0), select_shots(rows, 3, seed=0)
    assert a == b and len(set(a)) == 3
    assert len({rows[i]["metadata"]["library"] for i in a}) == 3


def test_select_shots_too_few():
    with pytest.raises(ValueError):
        select_shots(_rows(2), 3)


def test_real_shots_come_from_train_fold_only():
    datasets = pytest.importorskip("datasets")
    ds = datasets.load_dataset("xlangai/DS-1000", split="test")
    train, ev = fold_indices("A"), fold_indices("B")
    pos = select_shots([ds[i] for i in train], 3)
    ids = [train[p] for p in pos]
    assert not set(ids) & set(ev)
    assert not {family_key(ds[i]["metadata"]) for i in ids} & {family_key(ds[i]["metadata"]) for i in ev}
