"""Leak-free DS-1000 folds (P1.1).

DS-1000 only has a `test` split of 1000 problems. Problems come in families: one Origin problem plus
Surface / Semantic / Difficult-Rewrite perturbations of it, all sharing `metadata.perturbation_origin_id`
(unique only within a library). A split by index leaks family members across train and eval, so every
family is assigned to exactly one fold: grouped by `(library, perturbation_origin_id)`, stratified by
library (each library is split ~50/50), fixed seed.

The assignment is committed as `splits/ds1000_grouped_2fold.json` and must never change. Regenerate only
with `python -m modelquant.splits --generate` (refuses to overwrite an existing file).

Default protocol: train on fold A, evaluate on fold B. Folds are lists of dataset indices into
`load_dataset("xlangai/DS-1000", split="test")`.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

SPLIT_PATH = Path(__file__).resolve().parent.parent / "splits" / "ds1000_grouped_2fold.json"
SEED = 1234
FOLDS = ("A", "B")
VAL_PATH = SPLIT_PATH.with_name("ds1000_val_from_A.json")
VAL_SEED = 4321
VAL_FRAC = 0.2


def family_key(metadata: dict) -> tuple[str, int]:
    return metadata["library"], int(metadata["perturbation_origin_id"])


def build_assignment(metadatas: list[dict], seed: int = SEED) -> dict[str, list[int]]:
    """Return {"A": [indices], "B": [indices]}, sorted. Pure function of metadata and seed."""
    by_lib: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for idx, m in enumerate(metadatas):
        lib, origin = family_key(m)
        by_lib[lib][origin].append(idx)

    rng = random.Random(seed)
    folds: dict[str, list[int]] = {"A": [], "B": []}
    for lib in sorted(by_lib):
        families = sorted(by_lib[lib].items())
        rng.shuffle(families)
        # Largest families first (stable w.r.t. the shuffle), each goes to the currently smaller fold.
        families.sort(key=lambda kv: -len(kv[1]))
        sizes = {"A": 0, "B": 0}
        for _, members in families:
            target = "A" if sizes["A"] <= sizes["B"] else "B"
            folds[target].extend(members)
            sizes[target] += len(members)
    return {k: sorted(v) for k, v in folds.items()}


def load_split(path: Path = SPLIT_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fold_indices(fold: str, path: Path = SPLIT_PATH) -> list[int]:
    fold = fold.upper()
    if fold not in FOLDS:
        raise ValueError(f"fold must be one of {FOLDS}, got {fold!r}")
    return load_split(path)["folds"][fold]


def other_fold(fold: str) -> str:
    return "B" if fold.upper() == "A" else "A"


def check_no_leakage(metadatas: list[dict], folds: dict[str, list[int]]) -> None:
    """Raise AssertionError if the folds overlap, miss a problem, or share a (library, origin_id) family."""
    a, b = set(folds["A"]), set(folds["B"])
    assert not (a & b), f"{len(a & b)} problems are in both folds"
    assert a | b == set(range(len(metadatas))), "folds do not cover every problem exactly once"
    fam_a = {family_key(metadatas[i]) for i in a}
    fam_b = {family_key(metadatas[i]) for i in b}
    assert not (fam_a & fam_b), f"families in both folds: {sorted(fam_a & fam_b)[:5]}"


def build_validation(metadatas: list[dict], fold_a: list[int], frac: float = VAL_FRAC,
                     seed: int = VAL_SEED) -> list[int]:
    """P2.8: family-grouped validation subset of fold A (~`frac` of its problems, stratified by library).
    Whole families only, so no train/validation sibling leaks. Pure function of metadata, fold and seed."""
    by_lib: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for idx in fold_a:
        lib, origin = family_key(metadatas[idx])
        by_lib[lib][origin].append(idx)
    rng = random.Random(seed)
    val: list[int] = []
    for lib in sorted(by_lib):
        families = sorted(by_lib[lib].items())
        rng.shuffle(families)
        target = frac * sum(len(m) for _, m in families)
        n = 0
        for _, members in families:  # take shuffled families until the library quota is reached
            if n >= target:
                break
            val.extend(members)
            n += len(members)
    return sorted(val)


def load_validation(path: Path = VAL_PATH) -> list[int]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["indices"]


def train_indices(fold: str = "A", with_validation: bool = False) -> list[int]:
    """Dataset indices to train on. With `with_validation`, the frozen validation subset of fold A is removed."""
    idx = fold_indices(fold)
    if not with_validation:
        return idx
    if fold.upper() != "A":
        raise ValueError("the validation subset is carved out of fold A only")
    val = set(load_validation())
    return [i for i in idx if i not in val]


def generate_validation(path: Path = VAL_PATH) -> dict:
    from datasets import load_dataset
    if path.exists():
        raise SystemExit(f"{path} already exists. The validation subset is frozen; delete it by hand if you really mean to.")
    metadatas = list(load_dataset("xlangai/DS-1000", split="test")["metadata"])
    folds = load_split()["folds"]
    val = build_validation(metadatas, folds["A"])
    lib_counts: dict[str, int] = defaultdict(int)
    for i in val:
        lib_counts[metadatas[i]["library"]] += 1
    record = {
        "description": "Family-grouped validation subset (~20%) of DS-1000 fold A (P2.8). Training with validation on "
                       "uses fold A minus these. Disjoint from fold B by construction. Frozen; do not regenerate.",
        "parent_split": SPLIT_PATH.name, "seed": VAL_SEED, "frac": VAL_FRAC, "n_problems": len(val),
        "n_families": len({family_key(metadatas[i]) for i in val}), "per_library": dict(sorted(lib_counts.items())),
        "indices": val,
    }
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def generate(path: Path = SPLIT_PATH) -> dict:
    from datasets import load_dataset
    if path.exists():
        raise SystemExit(f"{path} already exists. The split is frozen; delete it by hand if you really mean to.")
    metadatas = list(load_dataset("xlangai/DS-1000", split="test")["metadata"])
    folds = build_assignment(metadatas)
    check_no_leakage(metadatas, folds)
    stats = {}
    for name, idxs in folds.items():
        lib_counts: dict[str, int] = defaultdict(int)
        for i in idxs:
            lib_counts[metadatas[i]["library"]] += 1
        stats[name] = {"n_problems": len(idxs),
                       "n_families": len({family_key(metadatas[i]) for i in idxs}),
                       "per_library": dict(sorted(lib_counts.items()))}
    record = {
        "description": "DS-1000 test split grouped by (library, perturbation_origin_id), stratified by "
                       "library. Default protocol: train on A, evaluate on B. Frozen; do not regenerate.",
        "dataset": "xlangai/DS-1000", "dataset_split": "test", "seed": SEED, "n_problems": len(metadatas),
        "stats": stats, "folds": folds,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="DS-1000 grouped 2-fold split")
    ap.add_argument("--generate", action="store_true", help="Create splits/ds1000_grouped_2fold.json")
    ap.add_argument("--generate_val", action="store_true", help="Create splits/ds1000_val_from_A.json (P2.8)")
    args = ap.parse_args()
    if args.generate_val:
        r = generate_validation()
        print(json.dumps({k: v for k, v in r.items() if k != "indices"}, indent=1))
    elif args.generate:
        print(json.dumps(generate()["stats"], indent=1))
    else:
        print(json.dumps(load_split()["stats"], indent=1))
