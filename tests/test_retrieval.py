import pytest

from modelquant.retrieval import BM25Index, ShotRetriever, tokenize
from modelquant.splits import family_key, fold_indices


def _row(prompt, lib="Pandas", origin=0, ref="x = 1\n"):
    return {"prompt": prompt, "reference_code": ref, "metadata": {"library": lib, "perturbation_origin_id": origin}}


ROWS = [
    _row("group dataframe by column and sum values", origin=1),
    _row("group dataframe by column and sum values again", origin=1),  # same family as above
    _row("plot a histogram with matplotlib", "Matplotlib", 2),
    _row("train a random forest classifier sklearn", "Sklearn", 3),
    _row("numpy array reshape to two dimensions", "Numpy", 4),
]
IDX = [10, 11, 12, 13, 14]


def test_tokenize():
    assert tokenize("df.groupby('A') + 12") == ["df", "groupby", "a", "12"]


def test_bm25_ranks_relevant_first():
    s = BM25Index([r["prompt"] for r in ROWS]).scores("histogram plot")
    assert max(range(len(s)), key=s.__getitem__) == 2


def test_retrieval_deterministic_and_dataset_indices():
    r = ShotRetriever(ROWS, IDX)
    a = r.retrieve("sum a dataframe grouped by column", k=3)
    assert a == ShotRetriever(ROWS, IDX).retrieve("sum a dataframe grouped by column", k=3)
    assert set(a) <= set(IDX) and a[0] in (10, 11)


def test_one_per_family_and_length_cap():
    r = ShotRetriever(ROWS, IDX)
    got = r.retrieve("group dataframe by column and sum values", k=3)
    assert len({family_key(ROWS[IDX.index(i)]["metadata"]) for i in got}) == 3
    long_rows = [_row("group dataframe", ref="y" * 5000, origin=9)] + ROWS
    assert 99 not in ShotRetriever(long_rows, [99] + IDX).retrieve("group dataframe", k=3)


def test_too_few_candidates():
    with pytest.raises(ValueError):
        ShotRetriever(ROWS[:2], IDX[:2]).retrieve("anything", k=3)


def test_real_retrieval_train_fold_only():
    datasets = pytest.importorskip("datasets")
    ds = datasets.load_dataset("xlangai/DS-1000", split="test")
    train, ev = fold_indices("A"), fold_indices("B")
    ret = ShotRetriever([ds[i] for i in train], train)
    ev_fams = {family_key(ds[i]["metadata"]) for i in ev}
    for i in ev[:60]:
        ids = ret.retrieve(ds[i]["prompt"], k=3)
        assert len(ids) == 3 and not set(ids) & set(ev)
        assert not {family_key(ds[j]["metadata"]) for j in ids} & ev_fams
