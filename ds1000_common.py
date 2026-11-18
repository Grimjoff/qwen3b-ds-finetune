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


def reference_body(row) -> str:
    """Reference solution of a DS-1000 row, indented to fit its BEGIN SOLUTION slot."""
    _, context = split_ds1000_prompt(row["prompt"])
    body = textwrap.dedent(row["reference_code"]).strip("\n")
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


def build_ds1000_example(row) -> str:
    """Full training text: prompt + indentation-correct solution body."""
    return f"{build_ds1000_prompt(row['prompt'])}{reference_body(row)}<|im_end|>"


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
