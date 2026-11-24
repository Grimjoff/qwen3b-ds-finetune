"""Unit tests for the error taxonomy (TASKS.md P0.4) and torch-free imports (P0.7)."""
import subprocess
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.modules.setdefault("unsloth", types.SimpleNamespace(FastLanguageModel=None))
sys.path.insert(0, str(REPO))

import pytest  # noqa: E402
from eval_ds1000 import classify_error, parse_exception_type  # noqa: E402


@pytest.mark.parametrize("stderr,expected", [
    ("Traceback (most recent call last):\n  File x\nIndentationError: unexpected indent", ("SYNTAX_ERROR", "IndentationError")),
    ("  File x\nSyntaxError: invalid syntax", ("SYNTAX_ERROR", "SyntaxError")),
    ("TabError: inconsistent use of tabs", ("SYNTAX_ERROR", "TabError")),
    ("Traceback\nAssertionError", ("ASSERTION_ERROR", "AssertionError")),
    ("Traceback\nKeyError: 'a'", ("RUNTIME_ERROR", "KeyError")),
    ("Traceback\nOverflowError: x", ("RUNTIME_ERROR", "OverflowError")),
    ("Traceback\nnumpy.linalg.LinAlgError: singular", ("RUNTIME_ERROR", "numpy.linalg.LinAlgError")),
    ("Traceback\nValueError: x\nWARNING: log line after", ("RUNTIME_ERROR", "ValueError")),
    ("segfault, no traceback", ("RUNTIME_ERROR", "UNKNOWN")),
    ("", ("RUNTIME_ERROR", "UNKNOWN")),
])
def test_classify_error(stderr, expected):
    assert classify_error("FAIL", stderr) == expected


def test_pass_and_timeout():
    assert classify_error("PASS", "") == ("NONE", "NONE")
    assert classify_error("TIMEOUT", "") == ("TIMEOUT", "TIMEOUT")


def test_parse_exception_type_message_with_colon():
    assert parse_exception_type("Traceback\nTypeError: unsupported operand: 'int' and 'str'") == "TypeError"


def test_common_imports_without_gpu_libs():
    code = "import sys; sys.modules['torch'] = None; sys.modules['unsloth'] = None; import modelquant.ds1000_common"
    res = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
