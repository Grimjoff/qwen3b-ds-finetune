"""P1.1: the committed DS-1000 folds must be family-disjoint, complete and stratified by library."""
import json
from collections import Counter

import pytest

from modelquant.splits import FOLDS, SPLIT_PATH, build_assignment, check_no_leakage, family_key, fold_indices

datasets = pytest.importorskip("datasets")


@pytest.fixture(scope="module")
def metadatas():
    return list(datasets.load_dataset("xlangai/DS-1000", split="test")["metadata"])


def test_no_family_in_both_folds(metadatas):
    folds = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["folds"]
    check_no_leakage(metadatas, folds)  # overlap, coverage and (library, origin_id) disjointness
    fam = {f: {family_key(metadatas[i]) for i in folds[f]} for f in FOLDS}
    assert not fam["A"] & fam["B"]


def test_folds_cover_all_problems_once(metadatas):
    a, b = fold_indices("A"), fold_indices("B")
    assert sorted(a + b) == list(range(len(metadatas)))


def test_balanced_per_library(metadatas):
    for lib in {m["library"] for m in metadatas}:
        n = [sum(metadatas[i]["library"] == lib for i in fold_indices(f)) for f in FOLDS]
        assert abs(n[0] - n[1]) <= 3, (lib, n)


def test_committed_split_matches_generator(metadatas):
    assert build_assignment(metadatas) == json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["folds"]
