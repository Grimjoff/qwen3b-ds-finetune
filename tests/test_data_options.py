"""CPU tests for the P2.3/P2.10 row-level data options (modelquant/data_options.py)."""
import pytest

from modelquant.data_options import apply_options, validate_options

LIBS = ["Pandas"] * 6 + ["Numpy"] * 3 + ["Scipy"] * 3
TEXTS = [f"t{i}" for i in range(len(LIBS))]


def test_exclude_drops_only_listed_library():
    out, st = apply_options(TEXTS, LIBS, "ds1000", {"exclude_libraries": ["Numpy"]}, seed=1)
    assert len(out) == 9 and st["excluded_rows"] == 3
    assert all(LIBS[TEXTS.index(t)] != "Numpy" for t in out)


def test_size_match_keeps_library_and_drops_equal_number_of_others():
    out, st = apply_options(TEXTS, LIBS, "ds1000", {"drop_random_like": ["Numpy"]}, seed=1)
    assert st["random_dropped_rows"] == 3 and len(out) == 9
    assert sum(LIBS[TEXTS.index(t)] == "Numpy" for t in out) == 3      # Numpy kept in full
    again, _ = apply_options(TEXTS, LIBS, "ds1000", {"drop_random_like": ["Numpy"]}, seed=1)
    other, _ = apply_options(TEXTS, LIBS, "ds1000", {"drop_random_like": ["Numpy"]}, seed=2)
    assert out == again and out != other                                # seeded


def test_held_out_and_size_matched_arms_have_equal_size():
    a, _ = apply_options(TEXTS, LIBS, "ds1000", {"exclude_libraries": ["Numpy"]}, seed=42)
    b, _ = apply_options(TEXTS, LIBS, "ds1000", {"drop_random_like": ["Numpy"]}, seed=42)
    assert len(a) == len(b)


def test_repeat_and_generic_sources_untouched_by_library_ops():
    out, st = apply_options(["g1", "g2"], None, "generic_curated", {"exclude_libraries": ["Numpy"]}, seed=1)
    assert out == ["g1", "g2"] and st == {}
    out, st = apply_options(TEXTS, LIBS, "ds1000", {"repeat": {"ds1000": 3}}, seed=1)
    assert out == TEXTS * 3 and st == {"repeat": 3}
    out, _ = apply_options(["g"], None, "generic_curated", {"repeat": {"ds1000": 3}}, seed=1)
    assert out == ["g"]


def test_misaligned_libraries_rejected():
    with pytest.raises(ValueError):
        apply_options(TEXTS, LIBS[:-1], "ds1000", {"exclude_libraries": ["Numpy"]}, seed=1)


def test_validate_options():
    base = {"sources": ["ds1000", "generic_curated"]}
    validate_options({**base, "repeat": {"ds1000": 3}, "exclude_libraries": ["Numpy"]})
    for bad in ({"repeat": {"rft": 2}}, {"repeat": {"ds1000": 0}}, {"repeat": {"ds1000": 99}},
                {"repeat": {"ds1000": True}}, {"exclude_libraries": ["numpy"]}, {"exclude_libraries": "Numpy"},
                {"exclude_libraries": ["Numpy"], "drop_random_like": ["Numpy"]}):
        with pytest.raises(ValueError):
            validate_options({**base, **bad})
    with pytest.raises(ValueError):
        validate_options({"sources": ["generic_curated"], "exclude_libraries": ["Numpy"]})
