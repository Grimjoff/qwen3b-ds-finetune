from unsloth import FastLanguageModel
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import textwrap
from threading import Thread
import time

import numpy as np
import torch
from datasets import load_dataset
from transformers import TextIteratorStreamer

from ds1000_common import build_ds1000_prompt, extract_solution, fit_solution_to_context


_EXC_LINE = re.compile(r"^([A-Za-z_]\w*(?:\.\w+)*)(:|$)")
_EXC_NAME = re.compile(r"^[\w.]*(Error|Exception|Exit|Interrupt|Warning|Iteration)$")
SYNTAX_EXCEPTIONS = {"SyntaxError", "IndentationError", "TabError"}


def parse_exception_type(stderr_text: str) -> str:
    """Exception class of a Python traceback (its last line, e.g. `KeyError: 'a'` -> `KeyError`).

    Scans upwards to the last line that looks like `<Name>Error|Exception|...: msg`, so a log line printed
    after the traceback doesn't hide it. Returns "UNKNOWN" if none.
    """
    lines = [ln.strip() for ln in stderr_text.strip().splitlines() if ln.strip()]
    if not lines:
        return "UNKNOWN"
    for ln in reversed(lines):
        m = _EXC_LINE.match(ln)
        if m and _EXC_NAME.match(m.group(1)):
            return m.group(1)
    return "UNKNOWN"


def classify_error(status: str, stderr_text: str) -> tuple[str, str]:
    """Classify a test run into (category, exception_type).

    category: NONE | TIMEOUT | SYNTAX_ERROR (SyntaxError/IndentationError/TabError) |
    ASSERTION_ERROR (wrong answer) | RUNTIME_ERROR (any other exception, or no traceback at all).
    exception_type is the raw exception class, "TIMEOUT" or "NONE".
    """
    if status == "PASS":
        return "NONE", "NONE"
    if status == "TIMEOUT":
        return "TIMEOUT", "TIMEOUT"
    exc = parse_exception_type(stderr_text)
    if exc.rsplit(".", 1)[-1] in SYNTAX_EXCEPTIONS:
        return "SYNTAX_ERROR", exc
    if exc.rsplit(".", 1)[-1] == "AssertionError":
        return "ASSERTION_ERROR", exc
    return "RUNTIME_ERROR", exc


# --- Execution environment -------------------------------------------------------------------
# Generated solutions are executed in a dedicated interpreter pinned to the official DS-1000
# library versions (see requirements-exec.txt), never in the training venv or whatever `python`
# happens to resolve to on PATH (on Windows inside a venv that is the *system* Python).
EXEC_ENV_LIBS = [
    "numpy", "pandas", "scipy", "sklearn", "matplotlib", "torch", "tensorflow",
    "seaborn", "statsmodels", "xgboost", "gensim", "yaml",
]
_REPO_DIR = Path(__file__).resolve().parent


def default_exec_python() -> Path:
    """`$DS1000_EXEC_PYTHON` if set, else the repo-local `.venv-exec` interpreter."""
    env = os.environ.get("DS1000_EXEC_PYTHON")
    if env:
        return Path(env)
    sub = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    return _REPO_DIR / ".venv-exec" / sub[0] / sub[1]


def exec_subprocess_env() -> dict[str, str]:
    """Clean env for test subprocesses: no inherited venv/PYTHONPATH, CPU only, quiet TF."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env.update({
        "CUDA_VISIBLE_DEVICES": "",
        "TF_CPP_MIN_LOG_LEVEL": "3",
        "TF_ENABLE_ONEDNN_OPTS": "0",
        "MPLBACKEND": "Agg",
        "PYTHONIOENCODING": "utf-8",
    })
    return env


def probe_exec_env(exec_python: Path) -> dict:
    """Return interpreter path, Python version and library versions of the execution env.

    Raises if the interpreter is missing or a DS-1000 library cannot be imported, so a broken
    environment fails loudly before any model is evaluated instead of silently failing tests.
    """
    if not exec_python.exists():
        raise FileNotFoundError(
            f"DS-1000 execution interpreter not found: {exec_python}\n"
            "Create it with:  py -3.10 -m venv .venv-exec && "
            ".venv-exec\\Scripts\\python -m pip install -r requirements-exec.txt\n"
            "or point --exec_python / $DS1000_EXEC_PYTHON at an equivalent interpreter."
        )
    probe = (
        "import importlib, json, sys\n"
        f"libs = {EXEC_ENV_LIBS!r}\n"
        "out = {'executable': sys.executable, 'python': sys.version.split()[0], 'libs': {}, 'missing': []}\n"
        "for name in libs:\n"
        "    try:\n"
        "        out['libs'][name] = getattr(importlib.import_module(name), '__version__', '?')\n"
        "    except Exception as e:\n"
        "        out['missing'].append(f'{name}: {type(e).__name__}: {e}')\n"
        "print(json.dumps(out))\n"
    )
    res = subprocess.run([str(exec_python), "-c", probe], capture_output=True, text=True,
                         timeout=300, env=exec_subprocess_env())
    if res.returncode != 0:
        raise RuntimeError(f"Execution env probe failed:\n{res.stderr}")
    info = json.loads(res.stdout.strip().splitlines()[-1])
    if info["missing"]:
        raise RuntimeError("Execution env is missing DS-1000 libraries:\n  " + "\n  ".join(info["missing"]))
    return info


def run_ds1000_test(
    prompt_text: str,
    code_context: str,
    solution: str,
    raw_output: str,
    save_dir: Path,
    file_prefix: str,
    exec_python: Path,
    timeout: int = 60,
) -> tuple[bool, str, str, str]:
    """Writes a self-contained test script (prompt, solution preview, DS-1000 grader) and runs it
    in `exec_python`, in a fresh temporary working directory (some tests write files, e.g. plots).
    Failure tracebacks are appended to the saved script.
    Returns: (passed, status_msg, error_type, exception_type)
    """
    save_dir = save_dir.resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    safe_prompt = prompt_text.replace('"""', "'''")
    safe_solution = solution.replace('"""', "'''")
    commented_solution = "\n".join(f"# {line}" for line in solution.splitlines())

    full_script = f'''"""
=== ORIGINAL DS-1000 PROMPT ===
{safe_prompt}
"""

# === MODEL GENERATED SOLUTION (PREVIEW ONLY - EXECUTED BELOW) ===
{commented_solution}
# === END MODEL SOLUTION ===


# === DS-1000 TEST HARNESS ===
{code_context}

if __name__ == "__main__":
    extracted_solution = r"""{safe_solution}"""
    test_execution(extracted_solution)
    if "test_string" in globals():
        test_string(extracted_solution)
'''

    for old in save_dir.glob(f"{file_prefix}_*.py"):  # stale result from a previous run
        old.unlink()
    script_path = save_dir / f"{file_prefix}.py"
    script_path.write_text(full_script, encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="ds1000_") as workdir:
        try:
            res = subprocess.run(
                [str(exec_python), str(script_path)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=timeout, cwd=workdir, env=exec_subprocess_env(),
            )
        except subprocess.TimeoutExpired:
            script_path.replace(save_dir / f"{file_prefix}_TIMEOUT.py")
            return False, "TIMEOUT", "TIMEOUT", "TIMEOUT"

    if res.returncode == 0:
        script_path.replace(save_dir / f"{file_prefix}_PASS.py")
        return True, "PASS", "NONE", "NONE"

    err_block = "\n\n# === FAILURE TRACEBACK ===\n" + "\n".join(
        f"# {line}" for line in res.stderr.strip().splitlines()
    )
    script_path.write_text(full_script + err_block, encoding="utf-8")

    err_lines = res.stderr.strip().splitlines()
    err_msg = err_lines[-1] if err_lines else "FAIL"
    err_type, exc_type = classify_error("FAIL", res.stderr)
    script_path.replace(save_dir / f"{file_prefix}_FAIL.py")
    return False, err_msg, err_type, exc_type


def load_baseline_token_map(baseline_path: Path | None) -> dict[int, int]:
    """Loads a mapping of problem_id -> generated_tokens from a baseline JSON."""
    if not baseline_path or not baseline_path.exists():
        return {}
    try:
        with open(baseline_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        token_map = {}
        for t in data.get("tasks", []):
            pid = t.get("problem_id")
            toks = t.get("generated_tokens")
            if pid is not None and toks is not None:
                token_map[pid] = toks
        return token_map
    except Exception as e:
        print(f"Warning: Could not load baseline token map from {baseline_path}: {e}")
        return {}


def save_benchmark_json(
    model_path: str,
    split_range: tuple[int, int],
    max_new_tokens: int,
    results: list[dict],
    baseline_path: Path | None = None,
    eval_results_dir: Path = Path("eval_results"),
    exec_env: dict | None = None,
) -> Path:
    eval_results_dir.mkdir(parents=True, exist_ok=True)
    model_tag = Path(model_path).name
    timestamp_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
    iso_timestamp = datetime.now().isoformat()

    latencies = [r["total"] for r in results]
    ttfts = [r["ttft"] for r in results]
    tps_list = [r["tps"] for r in results]
    gen_tokens = [r["generated_tokens"] for r in results]
    prompt_tokens = [r["prompt_tokens"] for r in results]
    pass_count = sum(1 for r in results if r["passed"])
    total_count = len(results)
    pass_rate = (pass_count / total_count * 100) if total_count > 0 else 0.0

    # Error taxonomy
    error_counts = {"SYNTAX_ERROR": 0, "ASSERTION_ERROR": 0, "RUNTIME_ERROR": 0, "TIMEOUT": 0, "OTHER_ERROR": 0}
    for r in results:
        etype = r.get("error_type", "NONE")
        if etype in error_counts:
            error_counts[etype] += 1
    exception_counts: dict[str, int] = {}
    for r in results:
        exc = r.get("exception_type")
        if exc and exc != "NONE":
            exception_counts[exc] = exception_counts.get(exc, 0) + 1
    exception_counts = dict(sorted(exception_counts.items(), key=lambda kv: (-kv[1], kv[0])))

    # Stop conditions
    stopped_by_eos_cnt = sum(1 for r in results if r.get("stop_reason") == "EOS_TOKEN")
    natural_stop_rate = (stopped_by_eos_cnt / total_count * 100) if total_count > 0 else 0.0

    # Token comparison vs baseline if available
    token_deltas = [r["token_delta_vs_base_pct"] for r in results if r.get("token_delta_vs_base_pct") is not None]
    avg_token_delta = round(float(np.mean(token_deltas)), 2) if token_deltas else None

    # Group by library
    lib_data = {}
    for r in results:
        lib = r["library"]
        if lib not in lib_data:
            lib_data[lib] = {"passed": 0, "total": 0, "latencies": [], "tps": [], "tokens": []}
        lib_data[lib]["total"] += 1
        if r["passed"]:
            lib_data[lib]["passed"] += 1
        lib_data[lib]["latencies"].append(r["total"])
        lib_data[lib]["tps"].append(r["tps"])
        lib_data[lib]["tokens"].append(r["generated_tokens"])

    per_library = {}
    for lib, data in lib_data.items():
        per_library[lib] = {
            "passed": data["passed"],
            "total": data["total"],
            "pass_rate_pct": round(data["passed"] / data["total"] * 100, 2),
            "avg_generated_tokens": round(float(np.mean(data["tokens"])), 1),
            "avg_latency_sec": round(float(np.mean(data["latencies"])), 4),
            "avg_speed_tps": round(float(np.mean(data["tps"])), 2),
        }

    peak_vram_mb = max((r.get("peak_vram_mb", 0.0) for r in results), default=0.0)
    ttft_latency_ratios = [(r["ttft"] / r["total"]) for r in results if r["total"] > 0]
    avg_ttft_ratio = round(float(np.mean(ttft_latency_ratios)), 4) if ttft_latency_ratios else 0.0

    benchmark_record = {
        "metadata": {
            "model_name_or_path": model_path,
            "model_tag": model_tag,
            "timestamp": iso_timestamp,
            "split_range": list(split_range),
            "total_evaluated": total_count,
            "max_new_tokens": max_new_tokens,
            "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "baseline_compared": str(baseline_path) if baseline_path else None,
            "exec_env": exec_env,
        },
        "summary": {
            "pass_at_1_pct": round(pass_rate, 2),
            "passed_count": pass_count,
            "total_count": total_count,
            "avg_generated_tokens": round(float(np.mean(gen_tokens)), 1),
            "median_generated_tokens": round(float(np.median(gen_tokens)), 1),
            "avg_prompt_tokens": round(float(np.mean(prompt_tokens)), 1),
            "avg_token_reduction_vs_base_pct": avg_token_delta,
            "avg_ttft_sec": round(float(np.mean(ttfts)), 4),
            "avg_speed_tps": round(float(np.mean(tps_list)), 2),
            "avg_latency_sec": round(float(np.mean(latencies)), 4),
            "latency_p50_sec": round(float(np.percentile(latencies, 50)), 4),
            "latency_p95_sec": round(float(np.percentile(latencies, 95)), 4),
            "ttft_to_latency_ratio": avg_ttft_ratio,
            "natural_stop_rate_pct": round(natural_stop_rate, 1),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "error_taxonomy": error_counts,
            "exception_types": exception_counts,
        },
        "per_library": per_library,
        "passed_problems": [r["problem_id"] for r in results if r["passed"]],
        "failed_problems": [r["problem_id"] for r in results if not r["passed"]],
        "tasks": results,
    }

    run_path = eval_results_dir / f"{model_tag}_{timestamp_slug}.json"
    latest_path = eval_results_dir / f"{model_tag}_latest.json"

    with open(run_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_record, f, indent=2)

    with open(latest_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_record, f, indent=2)

    print(f"Benchmark results saved to:\n  - {run_path}\n  - {latest_path}")
    return run_path


def _reference_check_line() -> str:
    """Methodology bullet from `scripts/check_references.py` output (full 1000-problem run)."""
    path = Path(__file__).resolve().parent / "reference_check.json"
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return (f"- **Harness validation**: the unmodified DS-1000 reference solutions run through the same "
                f"extract/fit/execute path as model outputs: **{d['passed']}/{d['total']} pass** "
                f"(checked {d['date']}; `scripts/check_references.py`), so the harness itself caps no model's score.")
    except (OSError, KeyError, ValueError):
        return "- **Harness validation**: not yet run (`python scripts/check_references.py`)."


def generate_benchmark_report(
    eval_results_dir: Path = Path("eval_results"),
    output_md_path: Path = Path("BENCHMARK.md"),
):
    """Scans all JSON results in eval_results_dir and compiles a production BENCHMARK.md."""
    if not eval_results_dir.exists():
        print(f"No results directory found at {eval_results_dir}")
        return

    model_runs = {}
    for p in sorted(eval_results_dir.glob("*.json")):
        if p.name.endswith("_latest.json"):
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            model_tag = data["metadata"]["model_tag"]
            ts = data["metadata"]["timestamp"]
            if model_tag not in model_runs or ts > model_runs[model_tag]["metadata"]["timestamp"]:
                model_runs[model_tag] = data
        except Exception as e:
            print(f"Warning: Failed to parse {p}: {e}")

    if not model_runs:
        for p in eval_results_dir.glob("*_latest.json"):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                model_tag = data["metadata"]["model_tag"]
                model_runs[model_tag] = data
            except Exception:
                pass

    if not model_runs:
        print("No valid benchmark JSON files found.")
        return

    # Sort models by Pass@1 descending
    sorted_models = sorted(
        model_runs.values(),
        key=lambda x: x["summary"]["pass_at_1_pct"],
        reverse=True,
    )

    lines = [
        "# DS-1000 Benchmark Leaderboard",
        "",
        "> Automated benchmark evaluation across Pandas, NumPy, and Scikit-Learn data science tasks.",
        "> Harness constraints: `max_new_tokens=256`, explicit `<|im_end|>` termination, tests executed in the pinned DS-1000 environment (`requirements-exec.txt`).",
        "",
        "## Overall Leaderboard (Unseen Split)",
        "",
        "| Model | Pass@1 (%) | Solved / Total | Avg Tokens | Token Δ vs Base | Avg TTFT (s) | Avg Speed (tok/s) | Avg Latency (s) | Latency p95 (s) | Peak VRAM | Last Evaluated |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for run in sorted_models:
        meta = run["metadata"]
        summ = run["summary"]
        ts_display = meta["timestamp"].split("T")[0] if "T" in meta["timestamp"] else meta["timestamp"][:10]
        
        token_delta_str = "Baseline"
        if summ.get("avg_token_reduction_vs_base_pct") is not None:
            val = summ["avg_token_reduction_vs_base_pct"]
            sign = "+" if val > 0 else ""
            token_delta_str = f"**{sign}{val:.1f}%**"

        vram_str = f"{summ.get('peak_vram_mb', 0.0):.0f} MB" if summ.get("peak_vram_mb") else "N/A"
        avg_toks_str = f"{summ.get('avg_generated_tokens', 0.0):.1f}"

        row = (
            f"| **`{meta['model_tag']}`** "
            f"| **{summ['pass_at_1_pct']:.1f}%** "
            f"| {summ['passed_count']}/{summ['total_count']} "
            f"| {avg_toks_str} "
            f"| {token_delta_str} "
            f"| {summ.get('avg_ttft_sec', 0.0):.3f}s "
            f"| {summ['avg_speed_tps']:.2f} "
            f"| {summ['avg_latency_sec']:.2f}s "
            f"| {summ.get('latency_p95_sec', 0.0):.2f}s "
            f"| {vram_str} "
            f"| {ts_display} |"
        )
        lines.append(row)

    # Error Taxonomy Table
    lines.extend([
        "",
        "## Failure Taxonomy & Termination Metrics",
        "",
        "| Model | Syntax Errors | Assertion Errors | Runtime Errors | Timeouts | Natural Stop % |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])

    for run in sorted_models:
        tag = run["metadata"]["model_tag"]
        summ = run["summary"]
        tax = summ.get("error_taxonomy", {})
        nat_stop = f"{summ.get('natural_stop_rate_pct', 0.0):.1f}%"
        lines.append(
            f"| `{tag}` | {tax.get('SYNTAX_ERROR', 0)} | {tax.get('ASSERTION_ERROR', 0)} | {tax.get('RUNTIME_ERROR', 0)} | {tax.get('TIMEOUT', 0)} | {nat_stop} |"
        )

    # Top raw exception types (runs from before P0.4 have no `exception_types`)
    lines.extend([
        "",
        "### Top exception types (failed tests)",
        "",
        "| Model | Top exception types |",
        "| :--- | :--- |",
    ])
    for run in sorted_models:
        exc = run["summary"].get("exception_types")
        top = ", ".join(f"{k} ({v})" for k, v in list(exc.items())[:5]) if exc else "n/a"
        lines.append(f"| `{run['metadata']['model_tag']}` | {top} |")

    # Per-Library Table
    lines.extend([
        "",
        "## Per-Library Performance",
        "",
        "| Model | Library | Pass@1 (%) | Solved / Total | Avg Tokens | Avg Speed (tok/s) | Avg Latency (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])

    for run in sorted_models:
        tag = run["metadata"]["model_tag"]
        for lib, data in run.get("per_library", {}).items():
            toks = f"{data.get('avg_generated_tokens', 0.0):.1f}"
            lines.append(
                f"| `{tag}` | {lib} | {data['pass_rate_pct']:.1f}% | {data['passed']}/{data['total']} | {toks} | {data['avg_speed_tps']:.1f} | {data['avg_latency_sec']:.2f}s |"
            )

    lines.extend([
        "",
        "## Evaluation Methodology",
        "- **Evaluation Split**: Unseen `test[0:150]` of `xlangai/DS-1000` (zero overlap with training set).",
        "- **Prompting**: ChatML `<|im_start|>user ... <|im_end|><|im_start|>assistant` with problem code context prefilled directly before `BEGIN SOLUTION`.",
        "- **Precision**: Models are loaded in 16-bit (pass `--load_in_4bit` for 4-bit). Solutions are re-indented to fit the `[insert]` slot of DS-1000 `def f(...)` problems.",
        "- **Execution Testing**: Code verified against original DS-1000 test cases with strict assertion checks, "
        "each problem in its own process and temp working dir, using a Python 3.10 interpreter pinned to the official "
        "DS-1000 library versions (pandas 1.5.3, numpy 1.26.4, ...; see `requirements-exec.txt`). "
        "Interpreter and library versions are recorded in each result JSON (`metadata.exec_env`).",
        _reference_check_line(),
        "- **Telemetry**: Real-time TTFT and tok/s tracked via `TextIteratorStreamer` with explicit `<|im_end|>` termination.",
        "",
        f"*Report generated automatically on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}.*",
    ])

    output_md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Updated benchmark report: {output_md_path.resolve()}")


def benchmark_ds1000(
    model_path: str,
    split_range=(0, 150),
    max_new_tokens: int = 256,
    baseline_path: Path | None = None,
    load_in_4bit: bool = False,
    exec_python: Path | None = None,
    exec_timeout: int = 60,
):
    # Validate the execution env *before* loading the model: a broken env must fail loudly.
    exec_python = Path(exec_python) if exec_python else default_exec_python()
    exec_env = probe_exec_env(exec_python)
    exec_env["timeout_sec"] = exec_timeout
    print(f"Execution env: {exec_env['executable']} (Python {exec_env['python']}, "
          f"pandas {exec_env['libs']['pandas']}, numpy {exec_env['libs']['numpy']})")

    print(f"Loading model: {model_path}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=2048,
        load_in_4bit=load_in_4bit,
    )
    FastLanguageModel.for_inference(model)

    # Disable max_length cap in generation config
    model.generation_config.max_length = None

    stop_token_ids = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")]
    if tokenizer.convert_tokens_to_ids("<|endoftext|>") is not None:
        stop_token_ids.append(tokenizer.convert_tokens_to_ids("<|endoftext|>"))
    stop_token_ids = list(set(tid for tid in stop_token_ids if tid is not None))

    # Baseline token map if comparison requested
    base_tokens_map = load_baseline_token_map(baseline_path)

    # Warmup pass
    warmup_inputs = tokenizer(
        ["<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"],
        return_tensors="pt"
    ).to("cuda")
    model.generate(**warmup_inputs, max_new_tokens=5, do_sample=False, eos_token_id=stop_token_ids)
    torch.cuda.synchronize()

    start_idx, end_idx = split_range
    print(f"Fetching xlangai/DS-1000 test split [{start_idx}:{end_idx}]...")
    ds = load_dataset("xlangai/DS-1000", split="test")
    eval_slice = ds.select(range(start_idx, end_idx))

    results = []
    model_tag = Path(model_path).name
    output_dir = Path("eval_outputs") / model_tag

    for i, row in enumerate(eval_slice):
        lib = row["metadata"]["library"]
        problem_id = row["metadata"].get("problem_id", start_idx + i)
        chat_prompt = build_ds1000_prompt(row["prompt"])
        inputs = tokenizer([chat_prompt], return_tensors="pt").to("cuda")
        prompt_len = int(inputs["input_ids"].shape[-1])
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

        torch.cuda.reset_peak_memory_stats()
        thread = Thread(
            target=model.generate,
            kwargs=dict(
                **inputs,
                streamer=streamer,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                do_sample=False,
                eos_token_id=stop_token_ids,
            ),
        )

        torch.cuda.synchronize()
        start = time.perf_counter()
        thread.start()

        ttft = None
        tokens, raw_output = 0, ""
        for tok in streamer:
            if ttft is None and tok != "":
                ttft = time.perf_counter() - start
            raw_output += tok
            tokens += 1

        thread.join()
        torch.cuda.synchronize()
        total_time = time.perf_counter() - start
        peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

        if ttft is None:
            ttft = total_time

        gen_time = max(total_time - ttft, 1e-6)
        tps = (tokens - 1) / gen_time if tokens > 1 else 0.0

        # Determine stop reason
        stop_reason = "MAX_TOKENS" if tokens >= max_new_tokens else "EOS_TOKEN"

        # Compare tokens against baseline for this specific problem
        token_delta_pct = None
        if problem_id in base_tokens_map and base_tokens_map[problem_id] > 0:
            base_toks = base_tokens_map[problem_id]
            token_delta_pct = round(((tokens - base_toks) / base_toks) * 100, 2)

        solution = fit_solution_to_context(extract_solution(raw_output), row["code_context"])
        file_prefix = f"{i+1:03d}_{lib}_p{problem_id}"
        passed, status, error_type, exception_type = run_ds1000_test(
            prompt_text=row["prompt"],
            code_context=row["code_context"],
            solution=solution,
            raw_output=raw_output,
            save_dir=output_dir,
            file_prefix=file_prefix,
            exec_python=exec_python,
            timeout=exec_timeout,
        )

        record = {
            "problem_index": i + 1,
            "problem_id": problem_id,
            "library": lib,
            "passed": passed,
            "status": status,
            "error_type": error_type,
            "exception_type": exception_type,
            "prompt_tokens": prompt_len,
            "generated_tokens": tokens,
            "stop_reason": stop_reason,
            "token_delta_vs_base_pct": token_delta_pct,
            "ttft": round(ttft, 4),
            "tps": round(tps, 2),
            "total": round(total_time, 4),
            "peak_vram_mb": round(peak_vram, 1),
        }
        results.append(record)

        delta_msg = f" | Δtok: {token_delta_pct}%" if token_delta_pct is not None else ""
        print(f"[{i+1}/{len(eval_slice)} | {lib}] {status} ({error_type}) | Toks: {tokens}{delta_msg} | TTFT: {ttft:.2f}s | TPS: {tps:.1f} | Lat: {total_time:.2f}s")

    pass_count = sum(1 for r in results if r["passed"])
    pass_rate = (pass_count / len(results)) * 100
    avg_tokens = sum(r["generated_tokens"] for r in results) / len(results)

    print("\n=== DS-1000 BENCHMARK SCORECARD ===")
    print(f"Model:       {model_path}")
    print(f"Pass@1:      {pass_rate:.1f}% ({pass_count}/{len(results)})")
    print(f"Avg Tokens:  {avg_tokens:.1f}")
    print(f"Avg TTFT:    {sum(r['ttft'] for r in results)/len(results):.3f}s")
    print(f"Avg Speed:   {sum(r['tps'] for r in results)/len(results):.2f} tok/s")
    print(f"Avg Latency: {sum(r['total'] for r in results)/len(results):.2f}s")

    # Save structured JSON
    save_benchmark_json(
        model_path=model_path,
        split_range=split_range,
        max_new_tokens=max_new_tokens,
        results=results,
        baseline_path=baseline_path,
        exec_env=exec_env,
    )

    # Regenerate summary report
    generate_benchmark_report()

    return pass_rate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate on DS-1000 benchmark harness")
    parser.add_argument("--model", type=str, default="unsloth/Qwen2.5-3B-Instruct", help="Model path or HF name to benchmark")
    parser.add_argument("--limit", type=int, default=150, help="Number of benchmark examples to evaluate")
    parser.add_argument("--start", type=int, default=0, help="Starting index in the DS-1000 test split")
    parser.add_argument("--max_new_tokens", type=int, default=256, help="Maximum new tokens to generate")
    parser.add_argument("--baseline", type=str, default=None, help="Path to baseline benchmark JSON for token comparison")
    parser.add_argument("--load_in_4bit", action="store_true", help="Load model in 4-bit (default: 16-bit, as shipped)")
    parser.add_argument("--exec_python", type=str, default=None,
                        help="Interpreter that executes DS-1000 tests (default: $DS1000_EXEC_PYTHON or ./.venv-exec)")
    parser.add_argument("--exec_timeout", type=int, default=60, help="Per-problem test timeout in seconds")
    parser.add_argument("--generate_report", action="store_true", help="Only generate BENCHMARK.md from existing JSON files")
    args = parser.parse_args()

    if args.generate_report:
        generate_benchmark_report()
    else:
        base_path = Path(args.baseline) if args.baseline else None
        # Auto-detect baseline if comparing a fine-tuned model and no baseline was explicitly passed
        if base_path is None:
            default_base = Path("eval_results/Qwen2.5-3B-Instruct_latest.json")
            if default_base.exists() and "Qwen2.5-3B-Instruct" not in args.model:
                base_path = default_base
                print(f"Auto-detected baseline run: {base_path}")

        benchmark_ds1000(
            model_path=args.model,
            split_range=(args.start, args.start + args.limit),
            max_new_tokens=args.max_new_tokens,
            baseline_path=base_path,
            load_in_4bit=args.load_in_4bit,
            exec_python=Path(args.exec_python) if args.exec_python else None,
            exec_timeout=args.exec_timeout,
        )
