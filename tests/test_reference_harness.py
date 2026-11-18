"""Harness validation sample (TASKS.md P0.3): reference solutions must pass through the exact
extract -> fit -> run path. Needs `datasets` and the `.venv-exec` interpreter, otherwise skipped.
Run with the training venv: `.venv\\Scripts\\python -m pytest tests/test_reference_harness.py`.
Full check: `python scripts/check_references.py`.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
pytest.importorskip("datasets")
import check_references as C  # noqa: E402

# 20 problems across all libraries, including ones that failed before P0.2 (flattened blocks,
# END SOLUTION `return` tail, `return` outside function, helper def before the slot).
SAMPLE = [0, 15, 111, 160,                 # Pandas
          340, 408, 450,                   # Numpy
          515, 576,                        # Matplotlib
          694, 701,                        # Tensorflow
          739, 764, 772,                   # Scipy
          820, 878, 923,                   # Sklearn
          945, 983, 986]                   # Pytorch


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    from datasets import load_dataset
    py = C.E.default_exec_python()
    if not Path(py).exists():
        pytest.skip(f"exec interpreter not found: {py}")
    return load_dataset("xlangai/DS-1000", split="test"), Path(py), tmp_path_factory.mktemp("refs")


def test_reference_sample_passes(env):
    ds, py, save_dir = env
    results = C.check_many(ds, SAMPLE, py, save_dir, workers=4, timeout=120)
    failed = [(r["index"], r["library"], r["status"]) for r in results if not r["passed"]]
    assert not failed, f"reference solutions failed through the harness: {failed}"
