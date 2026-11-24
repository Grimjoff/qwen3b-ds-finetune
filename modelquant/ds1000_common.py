import ast
import re
import textwrap
SYSTEM_PROMPT = (
    "You are an expert Python data science assistant. "
    "Write only the code that belongs at the BEGIN SOLUTION marker. "
    "Do not repeat imports, function headers or setup that is already in the code context. "
    "Output only executable Python code."
)

def split_ds1000_prompt(raw_prompt: str) -> tuple[str, str]:
    """Split a DS-1000 prompt into (problem text, code context)."""
    if "\nA:\n" in raw_prompt:
        problem, context = raw_prompt.split("\nA:\n", 1)
    elif "<code>" in raw_prompt:
        idx = raw_prompt.index("<code>")
        problem, context = raw_prompt[:idx], raw_prompt[idx:]
    else:
        problem, context = raw_prompt, ""

    context = re.sub(r"</?code>", "", context).strip("\n")   # drop ALL <code> tags
    return problem.strip(), context


def solution_indent(context: str) -> str:
    """Indentation of the BEGIN SOLUTION line (4 spaces inside `def f(...)`, else empty)."""
    m = re.search(r"^([ \t]*)#*\s*BEGIN SOLUTION", context, re.M)
    return m.group(1) if m else ""


def _user_turn(raw_prompt: str) -> str:
    problem, context = split_ds1000_prompt(raw_prompt)
    return f"{problem}\n\nCode context:\n```python\n{context}\n```"


TARGET_STYLES = ("raw", "inline")
_MARKER_RE = re.compile(r"^[ \t]*#+[ \t]*(BEGIN|END)[ \t]+SOLUTION[ \t]*$", re.I)
_SCAFFOLD_RE = re.compile(r"^[ \t]*#[ \t]*(def solve\b|return\b|[\w, ]+=[ \t]*solve\()")
_MUTATING_METHODS = {"append", "extend", "update", "pop", "remove", "insert", "sort", "clear", "setdefault",
                     "add", "discard", "fill", "resize", "put", "sort_values", "drop", "fillna", "replace"}


def strip_solution_markers(code: str) -> str:
    """Remove `### BEGIN SOLUTION` / `### END SOLUTION` lines (they leak into some training targets)."""
    return "\n".join(l for l in code.split("\n") if not _MARKER_RE.match(l))


def _root_name(node):
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


def _mutates(body: list, param: str) -> bool:
    """Conservative: does `body` possibly mutate the object bound to `param` in place?"""
    for stmt in body:
        for n in ast.walk(stmt):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AugAssign) else []
            if any(isinstance(t, (ast.Subscript, ast.Attribute)) and _root_name(t) == param for t in targets):
                return True
            if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name) and n.target.id == param:
                return True
            if isinstance(n, ast.Call):
                if any(k.arg == "inplace" for k in n.keywords):
                    return True
                if (isinstance(n.func, ast.Attribute) and n.func.attr in _MUTATING_METHODS
                        and _root_name(n.func.value) == param):
                    return True
    return False


def _inline_wrapper(code: str) -> str | None:
    """Inline `def g(a, b): ...; return X` + `result = g(a.copy(), b)`. None if the shape does not match."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    funcs = [i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef)]
    if len(funcs) != 1 or funcs[0] + 1 >= len(tree.body):
        return None
    fi = funcs[0]
    fn, call = tree.body[fi], tree.body[fi + 1]
    a = fn.args
    if (fn.decorator_list or a.vararg or a.kwarg or a.kwonlyargs or a.defaults or a.posonlyargs
            or not isinstance(call, ast.Assign) or len(call.targets) != 1
            or not isinstance(call.targets[0], ast.Name) or not isinstance(call.value, ast.Call)
            or not isinstance(call.value.func, ast.Name) or call.value.func.id != fn.name or call.value.keywords):
        return None
    params = [x.arg for x in a.args]
    if len(call.value.args) != len(params):
        return None
    copied = []
    for p, arg in zip(params, call.value.args):
        if isinstance(arg, ast.Name) and arg.id == p:
            continue
        if (isinstance(arg, ast.Call) and not arg.args and not arg.keywords and isinstance(arg.func, ast.Attribute)
                and arg.func.attr in ("copy", "__copy__") and isinstance(arg.func.value, ast.Name) and arg.func.value.id == p):
            copied.append(p)
            continue
        return None
    ret = fn.body[-1]
    if not isinstance(ret, ast.Return) or ret.value is None or sum(isinstance(n, ast.Return) for n in ast.walk(fn)) != 1:
        return None
    if any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.Global, ast.Nonlocal, ast.Await))
           or (isinstance(n, ast.Name) and n.id == fn.name) for n in ast.walk(fn)):
        return None
    if any(isinstance(n, ast.Name) and n.id == fn.name for stmt in tree.body[fi + 2:] for n in ast.walk(stmt)):
        return None
    lines = code.split("\n")
    block = textwrap.dedent("\n".join(lines[fn.body[0].lineno - 1: ret.end_lineno])).split("\n")
    k = ret.lineno - fn.body[0].lineno
    block[k] = re.sub(r"^(\s*)return\b\s*", rf"\1{call.targets[0].id} = ", block[k], count=1)
    pre_copy = [f"{p} = {p}.copy()" for p in copied if _mutates(fn.body, p)]
    head = lines[: fn.lineno - 1]
    tail = lines[call.end_lineno:]
    out = "\n".join(head + pre_copy + block + tail).strip("\n")
    try:
        ast.parse(out)
    except SyntaxError:
        return None
    return out


def normalize_reference(code: str) -> str | None:
    """Target style `inline` (P2.7): strip BEGIN/END SOLUTION markers and inline the DS-1000 annotator wrapper
    (`def g(df): ... return X` + `result = g(df.copy())`) into plain statements (`result = X`).

    Returns the normalized code (== marker-stripped input when there is no `def`), or None when a `def` is
    present but not of the simple inlinable shape (the caller then keeps the raw reference). Idempotent.
    """
    code = textwrap.dedent(code).strip("\n")
    if any(_MARKER_RE.match(l) for l in code.split("\n")):  # `solve` scaffolding: drop commented-out stubs
        code = "\n".join(l for l in code.split("\n") if not _SCAFFOLD_RE.match(l))
    code = strip_solution_markers(textwrap.dedent(code)).strip("\n")
    if not re.search(r"^def\s", code, re.M):
        return code
    return _inline_wrapper(code)


def reference_body(row, style: str = "raw") -> str:
    """Reference solution of a DS-1000 row, indented to fit its BEGIN SOLUTION slot.

    `style="raw"` (default) is the annotator's code unchanged; `"inline"` applies `normalize_reference`
    (falls back to raw when the wrapper shape is not inlinable). Few-shot prompts keep the default.
    """
    if style not in TARGET_STYLES:
        raise ValueError(f"target style must be one of {TARGET_STYLES}, got {style!r}")
    _, context = split_ds1000_prompt(row["prompt"])
    body = textwrap.dedent(row["reference_code"]).strip("\n")
    if style == "inline":
        body = normalize_reference(body) or body
    return textwrap.indent(body, solution_indent(context))


def build_ds1000_prompt(raw_prompt: str, shots: list | None = None) -> str:
    """Prompt up to the assistant turn. Use this for both training and inference.

    `shots` (optional): DS-1000 rows (dicts with `prompt` and `reference_code`) rendered as earlier
    user/assistant turns, in the same format as the final question (few-shot prompting, P1.3).
    Shots must come from the train fold, never from the eval fold. Without shots the prompt is unchanged.
    """
    text = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
    for shot in shots or []:
        text += (f"<|im_start|>user\n{_user_turn(shot['prompt'])}<|im_end|>\n"
                 f"<|im_start|>assistant\n{reference_body(shot)}<|im_end|>\n")
    return text + f"<|im_start|>user\n{_user_turn(raw_prompt)}<|im_end|>\n<|im_start|>assistant\n"


def build_chat_prompt(user_text: str, system: str = SYSTEM_PROMPT) -> str:
    """Generic ChatML prompt up to the assistant turn (same system prompt as training), for free-form
    questions in `inference.py`. DS-1000 problems should go through `build_ds1000_prompt` instead."""
    return (f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n")


def build_ds1000_example(row, target_style: str = "raw") -> str:
    """Full training text: prompt + indentation-correct solution body (`target_style`: see `reference_body`)."""
    return f"{build_ds1000_prompt(row['prompt'])}{reference_body(row, target_style)}<|im_end|>"


def select_shots(rows: list, k: int = 3, seed: int = 0, max_chars: int = 1000) -> list[int]:
    """Pick `k` few-shot examples from `rows` (the train-fold rows). Deterministic: a seeded shuffle,
    keeping short problems (prompt + solution <= max_chars) from distinct (library, origin) families and
    preferring distinct libraries. Returns positions into `rows`."""
    import random
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    chosen, libs, fams = [], set(), set()
    for relax in (False, True):  # second pass allows repeating a library
        for i in order:
            if len(chosen) == k:
                break
            m = rows[i]["metadata"]
            fam = (m["library"], m["perturbation_origin_id"])
            if i in chosen or fam in fams or (not relax and m["library"] in libs):
                continue
            if len(rows[i]["prompt"]) + len(rows[i]["reference_code"]) > max_chars:
                continue
            chosen.append(i)
            libs.add(m["library"])
            fams.add(fam)
    if len(chosen) < k:
        raise ValueError(f"could only find {len(chosen)} shots of {k}")
    return chosen


def extract_solution(text: str) -> str:
    """Cleans markdown fences, stray backticks, <code> tags, placeholder ellipses, and outer indentation."""
    if "BEGIN SOLUTION" in text:
        text = text.split("BEGIN SOLUTION")[-1]
    if "END SOLUTION" in text:
        head, tail = text.split("END SOLUTION", 1)
        head = re.sub(r"[ \t]*#*[ \t]*$", "", head)  # rest of the marker line (`    ### `)
        # Some references continue after the marker with the `return` the slot needs
        # (`### END SOLUTION`, a commented `# return result`, then `    return result`).
        # Keep such a tail; anything else after the marker is model chatter and is cut.
        tail_code = [l for l in tail.splitlines()
                     if l.strip() and not l.lstrip().startswith("#")]
        if tail_code and all(re.match(r"\s*return\b", l) for l in tail_code):
            text = head.rstrip() + "\n" + "\n".join(tail_code)
        else:
            text = head

    md_match = re.search(r"```(?:python)?\s*(.*?)\s*```", text, re.DOTALL)
    if md_match:
        text = md_match.group(1)

    text = re.sub(r"^\s*```(?:python)?\s*", "", text)
    text = re.sub(r"\s*```\s*$", "", text)
    text = re.sub(r"</?code>", "", text)

    lines = [
        line for line in text.splitlines()
        if not re.match(r"^\s*[A-Za-z_]\w*\s*=\s*\.\s*\.\s*\.\s*(?:#.*)?$", line)
    ]

    cleaned = "\n".join(lines).strip("\r\n")
    return textwrap.dedent(cleaned).strip()


def fit_solution_to_context(solution: str, code_context: str) -> str:
    """Re-indent an extracted (dedented) solution so it fits where DS-1000 substitutes `[insert]`.

    Only the `[insert]` slot decides the added indentation; the solution's own relative
    indentation is never changed (except the narrow first-line repair below).
    - `[insert]` on an indented line: the template supplies the first line's indent, later lines get it.
    - `[insert]` at column 0 after a line ending in `:` (`def f(...):`): body gets that line's indent + 4.
    - `[insert]` at column 0 after an indented non-header line (`    threshold = 0.75`): same indent,
      unless that line ends its block (`return ...`), then no indent.
    """
    # Repair for a stripped first line: "x = 1\n    y = 2\n    z = 3" (first line lost its indent
    # upstream, the rest kept one uniform indent). Only when no line opens a block, so real
    # structure ("import x\ndef g():\n    body", "for ...:\n    body") is never flattened.
    sol_lines = solution.splitlines()
    if len(sol_lines) > 1 and not sol_lines[0].startswith((" ", "\t")):
        rest = [r for r in sol_lines[1:] if r.strip()]
        indents = {len(r) - len(r.lstrip()) for r in rest}
        if (rest and len(indents) == 1 and 0 not in indents
                and not any(l.rstrip().endswith(":") for l in sol_lines)):
            cut = indents.pop()
            solution = "\n".join([sol_lines[0]] + [r[cut:] if r.strip() else r for r in sol_lines[1:]])

    lines = code_context.splitlines()
    for idx, line in enumerate(lines):
        if "[insert]" not in line:
            continue
        lead = line[: len(line) - len(line.lstrip())]
        if lead:  # first line is indented by the template, later lines need it too
            first, *rest = solution.splitlines() or [""]
            return "\n".join([first] + [lead + r if r.strip() else r for r in rest])
        prev = next((l for l in reversed(lines[:idx]) if l.strip()), "")
        base = prev[: len(prev) - len(prev.lstrip())]
        if prev.rstrip().endswith(":"):  # e.g. `def f(df=example_df):`
            base += "    "
        elif re.match(r"\s*(return|raise|pass|break|continue)\b", prev):
            base = ""  # previous block just ended (a helper def ending in `return ...`)
        if base:
            return "\n".join(base + r if r.strip() else r for r in solution.splitlines())
        break
    return solution
