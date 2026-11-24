"""P2.7: `normalize_reference` / `reference_body(style="inline")` (CPU only)."""
import ast

import pytest

from modelquant.ds1000_common import build_ds1000_example, normalize_reference, reference_body

WRAPPED = "def g(df):\n    return df.where(df.a > 1, 'other')\n\nresult = g(df.copy())\n"


def test_wrapper_inlined():
    assert normalize_reference(WRAPPED) == "result = df.where(df.a > 1, 'other')"


def test_multiline_body_and_copy_kept_when_mutated():
    code = "def g(df):\n    df['b'] = df.a * 2\n    return df\n\ndf = g(df.copy())\n"
    out = normalize_reference(code)
    assert out == "df = df.copy()\ndf['b'] = df.a * 2\ndf = df"
    ast.parse(out)


def test_copy_dropped_when_not_mutated_and_tf_copy():
    code = "def g(a, b):\n    c = tf.concat([a, b], 0)\n    return c\n\nresult = g(a.__copy__(), b)\n"
    assert normalize_reference(code) == "c = tf.concat([a, b], 0)\nresult = c"


def test_code_around_wrapper_kept():
    code = "import numpy as np\ndef g(x):\n    return x + 1\nresult = g(x)\nprint(result)"
    assert normalize_reference(code) == "import numpy as np\nresult = x + 1\nprint(result)"


@pytest.mark.parametrize("code", [
    "def g(df):\n    if df.empty:\n        return 0\n    return 1\n\nresult = g(df.copy())",       # two returns
    "def g(df):\n    return g(df.iloc[1:])\n\nresult = g(df.copy())",                              # recursion
    "def g(s):\n    return s\n\ndf = g(series.copy())",                                           # renamed arg
    "def g(df, k=2):\n    return df\n\nresult = g(df)",                                           # default arg
])
def test_non_matching_shapes_return_none(code):
    assert normalize_reference(code) is None


def test_plain_code_untouched_and_markers_stripped():
    assert normalize_reference("result = np.sum(a)") == "result = np.sum(a)"
    code = "# def solve(a):\n    ### BEGIN SOLUTION\n    y = a + 1\n    ### END SOLUTION\n    # return y\n    return y\n"
    out = normalize_reference(code)
    assert out == "y = a + 1\nreturn y"


def test_idempotent():
    once = normalize_reference(WRAPPED)
    assert normalize_reference(once) == once


def test_reference_body_styles():
    row = {"prompt": "Q\nA:\n<code>\nimport pandas as pd\n[insert]\n</code>\nBEGIN SOLUTION\n<code>\n",
           "reference_code": WRAPPED}
    assert reference_body(row) == WRAPPED.strip("\n")                      # raw is byte-identical to before
    assert reference_body(row, "inline") == "result = df.where(df.a > 1, 'other')"
    assert build_ds1000_example(row).endswith(WRAPPED.strip("\n") + "<|im_end|>")
    assert "def g" not in build_ds1000_example(row, "inline")
    with pytest.raises(ValueError):
        reference_body(row, "nope")


def test_fallback_to_raw_when_not_inlinable():
    code = "def g(s):\n    return s\n\ndf = g(series.copy())"
    row = {"prompt": "Q\nA:\n<code>\nx = 1\n</code>\nBEGIN SOLUTION\n<code>\n", "reference_code": code}
    assert reference_body(row, "inline") == code
