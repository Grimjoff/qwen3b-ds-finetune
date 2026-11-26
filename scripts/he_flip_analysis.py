"""P1.10: per-problem flip analysis of HumanEval+/MBPP+ (fine-tune vs its own base). CPU only, reads stored results.

Usage: python scripts/he_flip_analysis.py [--dataset humaneval|mbpp] [--json out.json] [--detail]
"""
import argparse
import ast
import json
import re
from pathlib import Path

GEN = Path(__file__).resolve().parent.parent / "eval_results" / "general"
PAIRS = [
    ("R1", "sft-mix-raw-q3b-s42", "Qwen2.5-3B-Instruct"),
    ("R2", "sft-mix-inline-q3b-s42", "Qwen2.5-3B-Instruct"),
    ("R3", "sft-mix-inline-c3b-s42", "Qwen2.5-Coder-3B-Instruct"),
]


def load_eval(tag, ds, raw):
    suffix = "_raw" if raw else ""
    d = json.loads((GEN / tag / f"{ds}_samples{suffix}_eval_results.json").read_text(encoding="utf-8"))
    out = {}
    for tid, lst in d["eval"].items():
        r = lst[0]
        out[tid] = r
    return out


def load_samples(tag, ds, raw):
    suffix = "_raw" if raw else ""
    out = {}
    for line in (GEN / tag / f"{ds}_samples{suffix}.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["task_id"]] = r
    return out


def passed(r):
    return r["base_status"] == "pass" and r["plus_status"] == "pass"


def entry_point_missing(code, tid_prompt_name=None):
    try:
        ast.parse(code)
    except SyntaxError:
        return "syntax"
    return None


def undefined_names(code):
    """Names that are loaded but never bound anywhere in the module (e.g. `reduce` without an import).

    Conservative: any binding anywhere (import, def, assign, arg, comprehension target) counts as defined.
    """
    import builtins
    tree = ast.parse(code)
    bound = set(dir(builtins))
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                bound.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(n.name)
            if not isinstance(n, ast.ClassDef):
                a = n.args
                for x in a.args + a.kwonlyargs + a.posonlyargs + [a.vararg, a.kwarg]:
                    if x is not None:
                        bound.add(x.arg)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            bound.add(n.id)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
        elif isinstance(n, ast.Lambda):
            for x in n.args.args:
                bound.add(x.arg)
    return sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - bound)


def double_recursion(code):
    """True if some function calls itself two or more times (naive recursion, timeout risk on '+' inputs)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for f in ast.walk(tree):
        if isinstance(f, ast.FunctionDef):
            calls = [c for c in ast.walk(f) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == f.name]
            if len(calls) >= 2:
                return True
    return False


def categorise(tid, ft_san, ft_raw_eval, ft_raw_sample, ft_san_sample, base_name):
    """Category for a problem the fine-tune fails ('+' criterion) in the sanitized run."""
    if ft_raw_eval is not None and passed(ft_raw_eval):
        return "f_sanitizer_damage"
    code = ft_san["solution"]
    raw = ft_raw_sample.get("solution", "") if ft_raw_sample else ""
    if entry_point_missing(code) == "syntax":
        return "e_syntax_or_truncation"
    if undefined_names(code):
        return "c_format_missing_name"
    if ft_san["base_status"] == "pass" and ft_san["plus_status"] != "pass":
        if double_recursion(code):
            return "g_inefficient_recursion_timeout"
        return "b_plus_only_edge_cases"
    if ft_san["base_status"] != "pass":
        # base tests fail: wrong logic, or format (NameError / missing function)
        return "a_wrong_logic"
    return "g_other"


def summarize(ds, detail=False):
    res = {}
    for label, ft, base in PAIRS:
        be = load_eval(base, ds, False)
        fe = load_eval(ft, ds, False)
        bre = load_eval(base, ds, True)
        fre = load_eval(ft, ds, True)
        fs = load_samples(ft, ds, True)
        fss = load_samples(ft, ds, False)
        ids = sorted(set(be) & set(fe))
        lost = [t for t in ids if passed(be[t]) and not passed(fe[t])]
        gained = [t for t in ids if not passed(be[t]) and passed(fe[t])]
        cats = {}
        cat_of = {}
        for t in lost:
            c = categorise(t, fe[t], fre.get(t), fs.get(t), fss.get(t), base)
            cats[c] = cats.get(c, 0) + 1
            cat_of[t] = c
        raw_lost = [t for t in ids if t in bre and t in fre and passed(bre[t]) and not passed(fre[t])]
        raw_gained = [t for t in ids if t in bre and t in fre and not passed(bre[t]) and passed(fre[t])]
        lens = lambda s: sum(len(r.get("solution", "")) for r in s.values()) / max(1, len(s))
        res[label] = dict(
            n=len(ids), base_pass=sum(passed(be[t]) for t in ids), ft_pass=sum(passed(fe[t]) for t in ids),
            lost=lost, gained=gained, raw_lost=raw_lost, raw_gained=raw_gained, cats=cats, cat_of=cat_of,
            mean_len_ft=lens(fss), mean_len_base=lens(load_samples(base, ds, False)),
            mean_len_raw_ft=lens(fs), mean_len_raw_base=lens(load_samples(base, ds, True)),
        )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="humaneval")
    ap.add_argument("--json")
    a = ap.parse_args()
    res = summarize(a.dataset)
    for k, v in res.items():
        print(k, {x: (len(y) if isinstance(y, list) else y) for x, y in v.items() if x != "cat_of"})
    lostsets = {k: set(v["lost"]) for k, v in res.items()}
    print("overlap R1&R2", len(lostsets["R1"] & lostsets["R2"]), "R2&R3", len(lostsets["R2"] & lostsets["R3"]),
          "all3", len(lostsets["R1"] & lostsets["R2"] & lostsets["R3"]))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
