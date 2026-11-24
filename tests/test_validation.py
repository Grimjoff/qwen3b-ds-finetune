"""P2.8: frozen validation subset (family-disjoint from the rest of fold A and from fold B) + curve collection."""
import json

import pytest

from modelquant.splits import (VAL_PATH, build_validation, family_key, fold_indices, load_validation, train_indices)

datasets = pytest.importorskip("datasets")


@pytest.fixture(scope="module")
def metadatas():
    return list(datasets.load_dataset("xlangai/DS-1000", split="test")["metadata"])


def test_val_is_inside_fold_a_and_disjoint_from_b():
    val, a, b = set(load_validation()), set(fold_indices("A")), set(fold_indices("B"))
    assert val and val <= a and not val & b


def test_val_families_disjoint_from_train_and_fold_b(metadatas):
    val = set(load_validation())
    rest = set(fold_indices("A")) - val
    fam = lambda s: {family_key(metadatas[i]) for i in s}  # noqa: E731
    assert not fam(val) & fam(rest)
    assert not fam(val) & fam(set(fold_indices("B")))


def test_val_size_and_every_library_present(metadatas):
    val = load_validation()
    assert 0.15 * len(fold_indices("A")) <= len(val) <= 0.27 * len(fold_indices("A"))
    assert {metadatas[i]["library"] for i in val} == {m["library"] for m in metadatas}


def test_committed_validation_matches_generator(metadatas):
    assert build_validation(metadatas, fold_indices("A")) == load_validation()
    assert json.loads(VAL_PATH.read_text(encoding="utf-8"))["n_problems"] == len(load_validation())


def test_train_indices():
    a = fold_indices("A")
    assert train_indices("A") == a
    tr = train_indices("A", with_validation=True)
    assert set(tr) | set(load_validation()) == set(a) and not set(tr) & set(load_validation())
    with pytest.raises(ValueError):
        train_indices("B", with_validation=True)
