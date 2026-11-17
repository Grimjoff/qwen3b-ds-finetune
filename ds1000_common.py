import unsloth
import torch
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


def build_ds1000_prompt(raw_prompt: str) -> str:
    """Prompt up to the assistant turn. Use this for both training and inference."""
    problem, context = split_ds1000_prompt(raw_prompt)
    user = f"{problem}\n\nCode context:\n```python\n{context}\n```"
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def build_ds1000_example(row) -> str:
    """Full training text: prompt + indentation-correct solution body."""
    _, context = split_ds1000_prompt(row["prompt"])
    body = textwrap.dedent(row["reference_code"]).strip("\n")
    body = textwrap.indent(body, solution_indent(context))
    return f"{build_ds1000_prompt(row['prompt'])}{body}<|im_end|>"

def extract_solution(text: str) -> str:
    """Cleans markdown fences, stray backticks, <code> tags, placeholder ellipses, and outer indentation."""
    if "BEGIN SOLUTION" in text:
        text = text.split("BEGIN SOLUTION")[-1]
    if "END SOLUTION" in text:
        text = text.split("END SOLUTION")[0]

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

    Some problems use `def f(...)` followed by `[insert]` with `[insert]` at column 0, so the
    solution must carry its own 4-space body indentation. Others place `[insert]`
    on an already-indented line; the template supplies the first line's indent only.
    """
    # If the first line lost its indent (whitespace stripped upstream) but the rest kept a
    # uniform one, and the first line doesn't open a block, dedent the rest to match it.
    sol_lines = solution.splitlines()
    if len(sol_lines) > 1 and not sol_lines[0].startswith((" ", "\t")) \
            and not sol_lines[0].rstrip().endswith(":"):
        rest = sol_lines[1:]
        indented = [r for r in rest if r.strip() and r.startswith((" ", "\t"))]
        if indented:
            cut = min(len(r) - len(r.lstrip()) for r in indented)
            rest = [r[cut:] if r.strip() and r.startswith((" ", "\t")) else r for r in rest]
            if all(not r.startswith((" ", "\t")) for r in rest if r.strip()):
                solution = "\n".join([sol_lines[0]] + rest)

    lines = code_context.splitlines()
    for idx, line in enumerate(lines):
        if "[insert]" not in line:
            continue
        lead = line[: len(line) - len(line.lstrip())]
        if lead:  # first line is indented by the template, later lines need it too
            first, *rest = solution.splitlines() or [""]
            return "\n".join([first] + [lead + r if r.strip() else r for r in rest])
        prev = next((l for l in reversed(lines[:idx]) if l.strip()), "")
        if prev.rstrip().endswith(":"):  # e.g. `def f(df=example_df):`
            base = prev[: len(prev) - len(prev.lstrip())] + "    "
            return "\n".join(base + r if r.strip() else r for r in solution.splitlines())
        break
    return solution
