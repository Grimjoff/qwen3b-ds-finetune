"""Unit tests for DS-1000 solution post-processing (TASKS.md P0.2)."""
import sys
import types
from pathlib import Path

# ds1000_common imports unsloth at module level (GPU only); stub it for these pure-text tests.
sys.modules.setdefault("unsloth", types.ModuleType("unsloth"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modelquant.ds1000_common import extract_solution, fit_solution_to_context as fit  # noqa: E402


def run(solution, context):
    return context.replace("[insert]", fit(solution, context))


def test_issue_reproduction_not_flattened():
    out = fit("result = []\nfor x in a:\n    result.append(x)", "x=1\n[insert]\nprint(result)")
    assert out == "result = []\nfor x in a:\n    result.append(x)"


def test_top_level_insert():
    sol = "import yaml\ndef g(df):\n    return df\nresult = g(df.copy())"
    assert fit(sol, "df = 1\n[insert]\n") == sol


def test_def_header_before_insert():
    ctx = "def f(df=example_df):\n[insert]\n"
    assert fit("result = df\nreturn result", ctx) == "    result = df\n    return result"


def test_nested_blocks_in_def():
    ctx = "def f(a):\n[insert]\n"
    sol = "r = []\nfor x in a:\n    if x:\n        r.append(x)\nreturn r"
    assert fit(sol, ctx) == "\n".join("    " + l for l in sol.splitlines())


def test_insert_after_non_header_line_inside_def():
    ctx = "def f(img):\n    threshold = 0.75\n[insert]\nimg = 1\n"
    assert fit("blobs = img > threshold\nreturn blobs", ctx) == \
        "    blobs = img > threshold\n    return blobs"


def test_indented_insert_line():
    ctx = "if True:\n    [insert]\n"
    assert fit("a = 1\nfor i in b:\n    a += i", ctx) == "a = 1\n    for i in b:\n        a += i"


def test_own_helper_def():
    sol = "def g(x):\n    return x + 1\nresult = g(2)"
    assert fit(sol, "[insert]\n") == sol
    assert fit(sol, "def f():\n[insert]\n") == "\n".join("    " + l for l in sol.splitlines())


def test_lost_first_indent_still_repaired():
    assert fit("a = 1\n    b = 2\n    c = 3", "[insert]") == "a = 1\nb = 2\nc = 3"


def test_extract_keeps_return_after_end_marker():
    ref = ("# def solve(data):\n    ### BEGIN SOLUTION\n    result = data\n    ### END SOLUTION\n"
           "    # return result\n# data1 = solve(data)\n\n    return result\n")
    assert extract_solution(ref) == "result = data\nreturn result"


def test_extract_cuts_chatter_after_end_marker():
    assert extract_solution("x = 1\n### END SOLUTION\nThis solves it.") == "x = 1"


def test_insert_after_finished_helper_def_not_indented():
    ctx = "def NDfx(x):\n    return x\n[insert]\nresult = prob\n"
    assert fit("norm = 1\nprob = norm", ctx) == "norm = 1\nprob = norm"
