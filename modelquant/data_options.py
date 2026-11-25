"""Row-level data options for `train.py` (P2.3 data mix, P2.10 held-out library). Pure functions, CPU only.

Config keys under `data` (defaults in the pending patch `scripts/patches/p2.3-data-options.patch`, which also wires
them into `train_data.build_texts`; this module is importable before the patch is applied):
- `repeat: {source: k}`: repeat that source's rows k times (P2.3 upsampling, e.g. `{ds1000: 3}`).
- `exclude_libraries: [Numpy]`: drop DS-1000-derived rows (`ds1000`, `rft`) of these libraries (P2.10 held-out arm).
- `drop_random_like: [Numpy]`: size-matched control (P2.10): keep those libraries, but drop as many random rows of
  the OTHER libraries as there are rows of the listed ones (so the arm has the held-out arm's size).
`exclude_libraries` and `drop_random_like` are mutually exclusive. Library ops apply only to sources that carry a
library per row (`LIBRARY_SOURCES`); generic sources are never touched by them.
"""
import random

LIBRARY_SOURCES = ("ds1000", "rft")
DS1000_LIBRARIES = ("Pandas", "Numpy", "Matplotlib", "Tensorflow", "Scipy", "Sklearn", "Pytorch")
MAX_REPEAT = 10


def default_options() -> dict:
    return {"repeat": {}, "exclude_libraries": [], "drop_random_like": []}


def validate_options(d: dict) -> None:
    """Raise ValueError for malformed option values in a `data` config section."""
    rep = d.get("repeat") or {}
    if not isinstance(rep, dict):
        raise ValueError("data.repeat must be a mapping {source: k}")
    for src, k in rep.items():
        if src not in d["sources"]:
            raise ValueError(f"data.repeat names source {src!r} which is not in data.sources")
        if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= MAX_REPEAT:
            raise ValueError(f"data.repeat[{src}] must be an int in 1..{MAX_REPEAT}, got {k!r}")
    ex = d.get("exclude_libraries") or []
    like = d.get("drop_random_like") or []
    for name, libs in (("exclude_libraries", ex), ("drop_random_like", like)):
        if not isinstance(libs, list):
            raise ValueError(f"data.{name} must be a list")
        bad = [x for x in libs if x not in DS1000_LIBRARIES]
        if bad:
            raise ValueError(f"data.{name}: unknown libraries {bad}, expected a subset of {DS1000_LIBRARIES}")
    if ex and like:
        raise ValueError("data.exclude_libraries and data.drop_random_like are mutually exclusive")
    if (ex or like) and not set(LIBRARY_SOURCES) & set(d["sources"]):
        raise ValueError("library options need the ds1000 or rft source")


def apply_options(texts: list[str], libraries: list[str] | None, source: str, opts: dict, seed: int) -> tuple[list[str], dict]:
    """Apply the options to one source's rows. `libraries[i]` is the library of `texts[i]` (None for generic
    sources). Returns (texts, stats); stats only has keys for what actually happened. Deterministic given `seed`."""
    stats: dict = {}
    ex = set(opts.get("exclude_libraries") or [])
    like = set(opts.get("drop_random_like") or [])
    if (ex or like) and source in LIBRARY_SOURCES:
        if libraries is None or len(libraries) != len(texts):
            raise ValueError("libraries must align with texts for a library source")
        if ex:
            keep = [i for i, lib in enumerate(libraries) if lib not in ex]
            stats["excluded_rows"] = len(texts) - len(keep)
        else:
            n_like = sum(lib in like for lib in libraries)
            others = [i for i, lib in enumerate(libraries) if lib not in like]
            if n_like > len(others):
                raise ValueError(f"cannot size-match: {n_like} rows to drop but only {len(others)} other rows")
            gone = set(random.Random(seed).sample(others, n_like))
            keep = [i for i in range(len(texts)) if i not in gone]
            stats["random_dropped_rows"] = n_like
        texts = [texts[i] for i in keep]
    k = (opts.get("repeat") or {}).get(source, 1)
    if k > 1:
        stats["repeat"] = k
        texts = texts * k
    return texts, stats
