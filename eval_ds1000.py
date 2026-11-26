from unsloth import FastLanguageModel
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from threading import Thread
import time

import numpy as np
import torch
from datasets import load_dataset
from transformers import TextIteratorStreamer

from modelquant.provenance import provenance
from modelquant.retrieval import MAX_CHARS as RETRIEVAL_MAX_CHARS, ShotRetriever
from modelquant.ds1000_common import build_ds1000_prompt, extract_solution, fit_solution_to_context, select_shots
from modelquant.splits import SPLIT_PATH, VAL_PATH, fold_indices, load_validation, other_fold
from modelquant.stats import compare_runs, describe_protocol, protocol_key, wilson_ci

# Bump on any change that can alter a verdict (extract/fit/exec harness). Runs are only compared in the
# report when they share it (P1.2). Legacy runs have none and are shown but never compared.
HARNESS_VERSION = "2026-11-18-p0"
BASE_TAG = "Qwen2.5-3B-Instruct"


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


def default_workers() -> int:
    """Test-execution parallelism: CPU cores - 1 (at least 1)."""
    return max(1, (os.cpu_count() or 2) - 1)


def run_tests_parallel(jobs: list[dict], workers: int | None = None, progress_every: int = 0) -> list[tuple]:
    """Run `run_ds1000_test(**job)` for every job in a thread pool (each test is its own subprocess, so
    threads suffice). Results are returned in job order, so `workers=1` and `workers=N` give identical output.
    Each job must use a distinct `file_prefix` (script files are kept for debugging).
    """
    workers = workers or default_workers()
    done = 0

    def _run(job):
        nonlocal done
        res = run_ds1000_test(**job)
        done += 1
        if progress_every and done % progress_every == 0:
            print(f"  tests: {done}/{len(jobs)}", flush=True)
        return res

    if workers == 1:
        return [_run(j) for j in jobs]
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(_run, jobs))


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



LATENCY_DIR_NAME = "latency"


def _percentile(values: list[float], q: float) -> float:
    return round(float(np.percentile(values, q)), 4) if values else 0.0


def _gpu_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def _precision(load_in_4bit: bool) -> str:
    return "4bit-nf4" if load_in_4bit else "16bit"


def save_benchmark_json(
    model_path: str,
    split: dict,
    max_new_tokens: int,
    results: list[dict],
    baseline_path: Path | None = None,
    eval_results_dir: Path = Path("eval_results"),
    exec_env: dict | None = None,
    extra_metadata: dict | None = None,
    model_tag: str | None = None,
) -> Path:
    """Write an *accuracy* result (no timing; see `save_latency_json`). Task records carry `raw_output`,
    so the run can be re-scored later with `--rescore` without regenerating."""
    eval_results_dir.mkdir(parents=True, exist_ok=True)
    model_tag = model_tag or Path(model_path).name
    timestamp_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
    iso_timestamp = datetime.now().isoformat()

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

    stopped_by_eos_cnt = sum(1 for r in results if r.get("stop_reason") == "EOS_TOKEN")
    natural_stop_rate = (stopped_by_eos_cnt / total_count * 100) if total_count > 0 else 0.0

    token_deltas = [r["token_delta_vs_base_pct"] for r in results if r.get("token_delta_vs_base_pct") is not None]
    avg_token_delta = round(float(np.mean(token_deltas)), 2) if token_deltas else None

    lib_data: dict[str, dict] = {}
    for r in results:
        d = lib_data.setdefault(r["library"], {"passed": 0, "total": 0, "tokens": []})
        d["total"] += 1
        d["passed"] += bool(r["passed"])
        d["tokens"].append(r["generated_tokens"])
    per_library = {
        lib: {
            "passed": d["passed"],
            "total": d["total"],
            "pass_rate_pct": round(d["passed"] / d["total"] * 100, 2),
            "avg_generated_tokens": round(float(np.mean(d["tokens"])), 1),
        }
        for lib, d in lib_data.items()
    }

    ptype_data: dict[str, dict] = {}
    for r in results:
        if r.get("perturbation_type"):
            d = ptype_data.setdefault(r["perturbation_type"], {"passed": 0, "total": 0})
            d["total"] += 1
            d["passed"] += bool(r["passed"])
    per_perturbation = {
        t: {**d, "pass_rate_pct": round(d["passed"] / d["total"] * 100, 2)} for t, d in sorted(ptype_data.items())
    }

    benchmark_record = {
        "metadata": {
            "mode": "accuracy",
            "model_name_or_path": model_path,
            "model_tag": model_tag,
            "timestamp": iso_timestamp,
            "split": split,
            "total_evaluated": total_count,
            "max_new_tokens": max_new_tokens,
            "gpu_device": _gpu_name(),
            "baseline_compared": str(baseline_path) if baseline_path else None,
            "exec_env": exec_env,
            "harness_version": HARNESS_VERSION,
            "provenance": provenance(),
            **(extra_metadata or {}),
        },
        "summary": {
            "pass_at_1_pct": round(pass_rate, 2),
            "passed_count": pass_count,
            "total_count": total_count,
            "avg_generated_tokens": round(float(np.mean(gen_tokens)), 1) if gen_tokens else 0.0,
            "median_generated_tokens": round(float(np.median(gen_tokens)), 1) if gen_tokens else 0.0,
            "avg_prompt_tokens": round(float(np.mean(prompt_tokens)), 1) if prompt_tokens else 0.0,
            "avg_token_reduction_vs_base_pct": avg_token_delta,
            "natural_stop_rate_pct": round(natural_stop_rate, 1),
            "error_taxonomy": error_counts,
            "exception_types": exception_counts,
        },
        "per_library": per_library,
        "per_perturbation_type": per_perturbation,
        "passed_problems": [r["problem_id"] for r in results if r["passed"]],
        "failed_problems": [r["problem_id"] for r in results if not r["passed"]],
        "tasks": results,
    }

    run_path = eval_results_dir / f"{model_tag}_{timestamp_slug}.json"
    latest_path = eval_results_dir / f"{model_tag}_latest.json"
    for p in (run_path, latest_path):
        with open(p, "w", encoding="utf-8") as f:
            json.dump(benchmark_record, f, indent=2)

    print(f"Benchmark results saved to:\n  - {run_path}\n  - {latest_path}")
    return run_path


def save_latency_json(
    model_path: str,
    results: list[dict],
    metadata: dict,
    eval_results_dir: Path = Path("eval_results"),
) -> Path:
    """Write a *latency* result to eval_results/latency/ (not picked up by the accuracy leaderboard)."""
    out_dir = eval_results_dir / LATENCY_DIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    model_tag = Path(model_path).name

    ttfts = [r["ttft"] for r in results]
    totals = [r["total"] for r in results]
    tps = [r["tps"] for r in results if r["tps"] > 0]
    gen_tokens = [r["generated_tokens"] for r in results]
    record = {
        "metadata": {"mode": "latency", "model_name_or_path": model_path, "model_tag": model_tag,
                     "timestamp": datetime.now().isoformat(), "gpu_device": _gpu_name(),
                     "total_evaluated": len(results), **metadata},
        "summary": {
            "avg_generated_tokens": round(float(np.mean(gen_tokens)), 1),
            "ttft_p50_sec": _percentile(ttfts, 50),
            "ttft_p95_sec": _percentile(ttfts, 95),
            "decode_tps_p50": round(float(np.percentile(tps, 50)), 2) if tps else 0.0,
            "decode_tps_mean": round(float(np.mean(tps)), 2) if tps else 0.0,
            "latency_p50_sec": _percentile(totals, 50),
            "latency_p95_sec": _percentile(totals, 95),
            "latency_mean_sec": round(float(np.mean(totals)), 4),
            "peak_vram_mb": round(max(r["peak_vram_mb"] for r in results), 1),
        },
        "tasks": results,
    }
    slug = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_path = out_dir / f"{model_tag}_{slug}.json"
    latest_path = out_dir / f"{model_tag}_latest.json"
    for p in (run_path, latest_path):
        p.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Latency results saved to:\n  - {run_path}\n  - {latest_path}")
    return run_path


def _reference_check_line() -> str:
    """Methodology bullet from `scripts/check_references.py` output (full 1000-problem run)."""
    path = Path(__file__).resolve().parent / "eval_results" / "reference_check.json"
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return (f"- **Harness validation**: the unmodified DS-1000 reference solutions run through the same "
                f"extract/fit/execute path as model outputs: **{d['passed']}/{d['total']} pass** "
                f"(checked {d['date']}; `scripts/check_references.py`), so the harness itself caps no model's score.")
    except (OSError, KeyError, ValueError):
        return "- **Harness validation**: not yet run (`python scripts/check_references.py`)."


def _latest_runs(directory: Path, glob: str = "*.json") -> list[dict]:
    """Newest result per model_tag among the timestamped JSONs of `directory` (falls back to *_latest)."""
    runs: dict[str, dict] = {}
    for pattern_filter in (lambda n: not n.endswith("_latest.json"), lambda n: n.endswith("_latest.json")):
        for p in sorted(directory.glob(glob)):
            if not pattern_filter(p.name):
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                tag, ts = data["metadata"]["model_tag"], data["metadata"]["timestamp"]
            except Exception as e:
                print(f"Warning: Failed to parse {p}: {e}")
                continue
            if tag not in runs or ts > runs[tag]["metadata"]["timestamp"]:
                runs[tag] = data
        if runs:
            break
    return list(runs.values())


def _fmt_ci(passed: int, total: int) -> str:
    lo, hi = wilson_ci(passed, total)
    return f"[{lo:.1f}, {hi:.1f}]"


def _stats_sections(sorted_models: list[dict]) -> list[str]:
    """Paired comparison vs the base model (only among runs sharing split + harness version + exec env),
    and breakdown by perturbation type."""
    lines = ["", "## Comparison vs Base Model (paired, problem by problem)", ""]
    groups: dict[tuple, list[dict]] = {}
    excluded = []
    for run in sorted_models:
        key = protocol_key(run["metadata"])
        if key is None:
            excluded.append(run["metadata"]["model_tag"])
        else:
            groups.setdefault(key, []).append(run)

    lines.append("> Only runs with the same split, harness version and exec env are compared. "
                 "`p` = exact two-sided McNemar test on the discordant problems; the difference CI is a "
                 "paired bootstrap (10k resamples) in percentage points. 95% CIs in the leaderboard are Wilson intervals.")
    lines.append("")
    if excluded:
        lines.append("Excluded (legacy runs without split/harness metadata, not comparable): "
                     + ", ".join(f"`{t}`" for t in sorted(excluded)) + ".")
        lines.append("")
    if not groups:
        lines.append("No comparable runs yet.")
        lines.append("")
    for key, runs in groups.items():
        lines.append(f"**Protocol:** {describe_protocol(key)}")
        lines.append("")
        base = next((r for r in runs if r["metadata"]["model_tag"] == BASE_TAG), None)
        if base is None:
            lines.append(f"No `{BASE_TAG}` run under this protocol, so no comparison is possible.")
            lines.append("")
            continue
        lines.extend([
            "| Model | Pass@1 (%) | 95% CI | Both | Only model | Only base | McNemar p | Δ vs base (pp) [95% CI] |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for run in runs:
            s = run["summary"]
            ci = _fmt_ci(s["passed_count"], s["total_count"])
            if run is base:
                lines.append(f"| `{BASE_TAG}` (base) | {s['pass_at_1_pct']:.1f} | {ci} | – | – | – | – | – |")
                continue
            c = compare_runs(run["tasks"], base["tasks"])
            sig = " *" if c["mcnemar_p"] < 0.05 else ""
            lines.append(
                f"| `{run['metadata']['model_tag']}` | {s['pass_at_1_pct']:.1f} | {ci} | {c['both']} "
                f"| {c['only_a']} | {c['only_b']} | {c['mcnemar_p']:.3f}{sig} "
                f"| {c['diff_pp']:+.1f} [{c['diff_lo']:+.1f}, {c['diff_hi']:+.1f}] |")
        lines.extend(["", "`*` = p < 0.05 (no multiple-comparison correction).", ""])

    lines.extend(["## Performance by Perturbation Type", "",
                  "> Origin = the original problem; Surface/Semantic = light rewrites; Difficult-Rewrite = "
                  "substantially changed. A gap between Origin and Difficult-Rewrite separates memorizing from generalizing. "
                  "Small cells (n < 30) are very noisy.", "",
                  "| Model | Perturbation type | Pass@1 (%) | 95% CI | Solved / Total |",
                  "| :--- | :--- | :---: | :---: | :---: |"])
    any_row = False
    for run in sorted_models:
        for ptype, d in run.get("per_perturbation_type", {}).items():
            any_row = True
            lines.append(f"| `{run['metadata']['model_tag']}` | {ptype} | {d['pass_rate_pct']:.1f}% "
                         f"| {_fmt_ci(d['passed'], d['total'])} | {d['passed']}/{d['total']} |")
    if not any_row:
        lines.append("| n/a (runs predate P1.2; re-run or `--rescore`) | | | | |")
    return lines


SPEC_DIR_NAME = "spec"


def _spec_section(spec_dir: Path) -> list[str]:
    """P6.1: speculative-decoding table from eval_results/spec/*_latest.json (`_rescore` and timestamped files are
    skipped). Returns [] when there are no results, so the section is omitted."""
    from modelquant.spec_decode import spec_table_lines
    recs = []
    for p in sorted(spec_dir.glob("*_latest.json")) if spec_dir.exists() else []:
        if p.name.endswith("_rescore.json"):
            continue
        try:
            recs.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception as e:
            print(f"Warning: Failed to parse {p}: {e}")
    table = spec_table_lines(recs)
    if not table:
        return []
    return ["", "## Speculative decoding (P6.1, P6.2)", "",
            "> Own greedy draft/verify loop, batch size 1, `max_new_tokens=256`, harness `2026-11-18-p0`. alpha = accepted / proposed "
            "draft tokens (micro average, bootstrap CI over problems); speed-up = plain greedy latency / speculative latency "
            "(paired bootstrap; < 1 means slower). `fold` rows cover all of fold B (latency shown for every problem), `subset` rows the "
            "fixed 50-problem latency subset. Lossless mismatches = problems whose speculative output differs from plain greedy "
            "(bf16 near-ties between Unsloth's single-token decode kernel and the multi-token verify pass; deterministic, "
            "see FINDINGS.md). Source: `eval_results/spec/`, `scripts/spec_decode_bench.py`.",
            ""] + table


def generate_benchmark_report(
    eval_results_dir: Path = Path("eval_results"),
    output_md_path: Path = Path("BENCHMARK.md"),
):
    """Compile BENCHMARK.md: accuracy leaderboard from eval_results/*.json, latency table from
    eval_results/latency/*.json."""
    if not eval_results_dir.exists():
        print(f"No results directory found at {eval_results_dir}")
        return

    sorted_models = sorted(_latest_runs(eval_results_dir), key=lambda x: x["summary"]["pass_at_1_pct"], reverse=True)
    if not sorted_models:
        print("No valid benchmark JSON files found.")
        return
    latency_runs = sorted(_latest_runs(eval_results_dir / LATENCY_DIR_NAME), key=lambda x: x["metadata"]["model_tag"])

    lines = [
        "# DS-1000 Benchmark Leaderboard",
        "",
        "> Automated benchmark evaluation on DS-1000. Accuracy and latency are measured separately.",
        "> Harness constraints: `max_new_tokens=256`, greedy decoding, explicit `<|im_end|>` termination, tests executed in the pinned DS-1000 environment (`requirements-exec.txt`).",
        "",
        "## Accuracy Leaderboard",
        "",
        "| Model | Precision | Pass@1 (%) | 95% CI (Wilson) | Solved / Total | Avg Tokens | Median Tokens | Avg Δ vs Base | Median Δ vs Base | Per-problem mean Δ | Natural Stop % | Harness | Last Evaluated |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    base_summ = next((r["summary"] for r in sorted_models if r["metadata"]["model_tag"] == BASE_TAG), None)

    def _delta(key: str, summ: dict) -> str:
        if base_summ is None or summ is base_summ or not base_summ.get(key) or summ.get(key) is None:
            return "–"
        return f"{(summ[key] - base_summ[key]) / base_summ[key] * 100:+.1f}%"

    for run in sorted_models:
        meta = run["metadata"]
        summ = run["summary"]
        ts_display = meta["timestamp"].split("T")[0] if "T" in meta["timestamp"] else meta["timestamp"][:10]

        token_delta_str = "Baseline"
        if summ.get("avg_token_reduction_vs_base_pct") is not None:
            val = summ["avg_token_reduction_vs_base_pct"]
            sign = "+" if val > 0 else ""
            token_delta_str = f"**{sign}{val:.1f}%**"

        lines.append(
            f"| **`{meta['model_tag']}`** "
            f"| {meta.get('precision', 'n/a')} "
            f"| **{summ['pass_at_1_pct']:.1f}%** "
            f"| {_fmt_ci(summ['passed_count'], summ['total_count'])} "
            f"| {summ['passed_count']}/{summ['total_count']} "
            f"| {summ.get('avg_generated_tokens', 0.0):.1f} "
            f"| {summ.get('median_generated_tokens', 0.0):.1f} "
            f"| {_delta('avg_generated_tokens', summ)} "
            f"| {_delta('median_generated_tokens', summ)} "
            f"| {token_delta_str} "
            f"| {summ.get('natural_stop_rate_pct', 0.0):.1f}% "
            f"| {meta.get('harness_version', 'legacy')} "
            f"| {ts_display} |"
        )
    lines.extend(["", "> Rows are sorted by point estimate, but differences of a few problems are within the CIs "
                  "(see the paired comparison below). `legacy` harness = old results, not comparable. "
                  "Avg/Median Δ compare the run's mean/median generated tokens with the base model's; "
                  "\"Per-problem mean Δ\" is the average of per-problem percentage changes, which is dominated by "
                  "problems where the base answered very briefly, so prefer the other two."])

    lines.extend(_stats_sections(sorted_models))

    # Latency table (separate protocol: fixed subset, batch size 1, warmup)
    lines.extend(["", "## Latency (fixed subset, batch size 1)", ""])
    if latency_runs:
        lines.extend([
            "> Only compare rows with the same precision and backend. Latency mixes \"fewer tokens\" with \"cheaper per token\"; see Avg Tokens.",
            "",
            "| Model | Precision | Problems | Avg Tokens | TTFT p50 (s) | Decode tok/s (p50) | Latency mean (s) | Latency p50 (s) | Latency p95 (s) | Peak VRAM | GPU |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ])
        for run in latency_runs:
            m, s = run["metadata"], run["summary"]
            lines.append(
                f"| `{m['model_tag']}` | {m.get('precision', 'n/a')} | {m['total_evaluated']} "
                f"| {s['avg_generated_tokens']:.1f} | {s['ttft_p50_sec']:.3f} | {s['decode_tps_p50']:.1f} "
                f"| {s['latency_mean_sec']:.2f} | {s['latency_p50_sec']:.2f} | {s['latency_p95_sec']:.2f} | {s['peak_vram_mb']:.0f} MB "
                f"| {m.get('gpu_device', 'n/a')} |"
            )
    else:
        lines.append("No latency runs yet (`python eval_ds1000.py --mode latency --model <path>`).")

    lines.extend(_spec_section(eval_results_dir / SPEC_DIR_NAME))

    lines.extend([
        "",
        "## Failure Taxonomy",
        "",
        "| Model | Syntax Errors | Assertion Errors | Runtime Errors | Timeouts |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for run in sorted_models:
        tax = run["summary"].get("error_taxonomy", {})
        lines.append(
            f"| `{run['metadata']['model_tag']}` | {tax.get('SYNTAX_ERROR', 0)} | {tax.get('ASSERTION_ERROR', 0)} "
            f"| {tax.get('RUNTIME_ERROR', 0)} | {tax.get('TIMEOUT', 0)} |"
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

    lines.extend([
        "",
        "## Per-Library Performance",
        "",
        "| Model | Library | Pass@1 (%) | Solved / Total | Avg Tokens |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ])
    for run in sorted_models:
        tag = run["metadata"]["model_tag"]
        for lib, data in run.get("per_library", {}).items():
            lines.append(
                f"| `{tag}` | {lib} | {data['pass_rate_pct']:.1f}% | {data['passed']}/{data['total']} "
                f"| {data.get('avg_generated_tokens', 0.0):.1f} |"
            )

    lines.extend([
        "",
        "## Evaluation Methodology",
        "- **Evaluation Split**: family-grouped folds of `xlangai/DS-1000` (`splits/ds1000_grouped_2fold.json`); "
        "no `(library, perturbation_origin_id)` family appears in both train and eval. DS-1000 is used for "
        "in-domain adaptation, not as an unseen benchmark.",
        "- **Prompting**: ChatML `<|im_start|>user ... <|im_end|><|im_start|>assistant` with problem code context prefilled directly before `BEGIN SOLUTION`.",
        "- **Precision**: Models are loaded in 16-bit (pass `--load_in_4bit` for 4-bit); the precision is recorded per run. Solutions are re-indented to fit the `[insert]` slot of DS-1000 `def f(...)` problems.",
        "- **Accuracy mode**: batched greedy generation (left padding, no streamer). Raw model outputs are stored in the result JSON; `--rescore <json>` re-runs the tests on them after a harness change, without regenerating. Batched greedy can flip a few problems versus single-prompt generation through padding/batching numerics.",
        "- **Latency mode**: fixed subset (seeded random sample of 50 problems from the eval fold, B by default), warmup, batch size 1, streamed generation; TTFT, decode tok/s and end-to-end latency (p50/p95) plus peak VRAM. No tests are run.",
        "- **Execution Testing**: Code verified against original DS-1000 test cases with strict assertion checks, "
        "each problem in its own process and temp working dir (run in parallel, CPU cores - 1 workers), using a Python 3.10 interpreter pinned to the official "
        "DS-1000 library versions (pandas 1.5.3, numpy 1.26.4, ...; see `requirements-exec.txt`). "
        "Interpreter and library versions are recorded in each result JSON (`metadata.exec_env`).",
        _reference_check_line(),
        "",
        f"*Report generated automatically on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}.*",
    ])

    output_md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Updated benchmark report: {output_md_path.resolve()}")


# --- Model loading / generation --------------------------------------------------------------

def load_model(model_path: str, load_in_4bit: bool):
    """Load model + tokenizer for inference. Returns (model, tokenizer, stop_token_ids).

    A missing `models/<run>` with an existing `adapters/<run>` is rebuilt on demand (adapter-only storage) and
    deleted at process exit; recorded model names/tags keep using the original path.
    """
    from modelquant.merged_cache import resolve_for_load
    model_path = resolve_for_load(model_path)
    print(f"Loading model: {model_path} ({_precision(load_in_4bit)})...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=4096,
        load_in_4bit=load_in_4bit,
    )
    FastLanguageModel.for_inference(model)
    model.generation_config.max_length = None  # don't let a default max_length cap generation

    stop_token_ids = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")]
    if tokenizer.convert_tokens_to_ids("<|endoftext|>") is not None:
        stop_token_ids.append(tokenizer.convert_tokens_to_ids("<|endoftext|>"))
    stop_token_ids = sorted(set(tid for tid in stop_token_ids if tid is not None))
    return model, tokenizer, stop_token_ids


def generate_batched(model, tokenizer, prompts: list[str], stop_token_ids: list[int],
                     max_new_tokens: int, batch_size: int) -> list[dict]:
    """Greedy batched generation with left padding. Prompts are processed in length-sorted batches
    (less padding) and results are returned in the original order.

    Per prompt: raw_output (special tokens stripped), prompt_tokens, generated_tokens (stop token not
    counted, like the streamer-based count it replaces) and stop_reason (EOS_TOKEN | MAX_TOKENS).
    """
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    terminators = set(stop_token_ids) | {tokenizer.pad_token_id}

    lengths = [len(tokenizer(p)["input_ids"]) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: lengths[i])
    out: list[dict | None] = [None] * len(prompts)

    for b in range(0, len(order), batch_size):
        idxs = order[b:b + batch_size]
        enc = tokenizer([prompts[i] for i in idxs], return_tensors="pt", padding=True).to("cuda")
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False,
                eos_token_id=stop_token_ids, pad_token_id=tokenizer.pad_token_id,
            )
        for row, i in zip(gen[:, in_len:].tolist(), idxs):
            n, hit_stop = len(row), False
            for k, tid in enumerate(row):
                if tid in terminators:
                    n, hit_stop = k, True
                    break
            out[i] = {
                "raw_output": tokenizer.decode(row[:n], skip_special_tokens=True),
                "prompt_tokens": lengths[i],
                "generated_tokens": n,
                "stop_reason": "EOS_TOKEN" if hit_stop else "MAX_TOKENS",
            }
        print(f"  generated {min(b + batch_size, len(order))}/{len(order)}", flush=True)
        del enc, gen
        torch.cuda.empty_cache()
    return out


# --- Scoring (shared by fresh runs and --rescore) ---------------------------------------------

def score_rows(rows: list, tasks: list[dict], output_dir: Path, exec_python: Path,
               exec_timeout: int, workers: int | None) -> None:
    """Run the DS-1000 tests for `tasks[i]` (needs `raw_output`) against dataset row `rows[i]` in parallel and
    fill in passed/status/error_type/exception_type."""
    jobs = []
    for i, (row, t) in enumerate(zip(rows, tasks)):
        solution = fit_solution_to_context(extract_solution(t["raw_output"]), row["code_context"])
        jobs.append(dict(
            prompt_text=row["prompt"], code_context=row["code_context"], solution=solution,
            raw_output=t["raw_output"], save_dir=output_dir,
            file_prefix=f"{t['problem_index']:03d}_{t['library']}_p{t['problem_id']}",
            exec_python=exec_python, timeout=exec_timeout,
        ))
    workers = workers or default_workers()
    print(f"Running {len(jobs)} tests with {workers} workers...")
    t0 = time.perf_counter()
    results = run_tests_parallel(jobs, workers, progress_every=50)
    print(f"Tests finished in {time.perf_counter() - t0:.0f}s")
    for t, (passed, status, error_type, exception_type) in zip(tasks, results):
        t.update(passed=passed, status=status, error_type=error_type, exception_type=exception_type)


def print_scorecard(model_path: str, results: list[dict]) -> float:
    pass_count = sum(1 for r in results if r["passed"])
    pass_rate = pass_count / len(results) * 100
    print("\n=== DS-1000 ACCURACY SCORECARD ===")
    print(f"Model:       {model_path}")
    print(f"Pass@1:      {pass_rate:.1f}% ({pass_count}/{len(results)})")
    print(f"Avg Tokens:  {sum(r['generated_tokens'] for r in results) / len(results):.1f}")
    return pass_rate


def _load_rows(ds, indices: list[int]) -> list:
    return [ds[i] for i in indices]


# --- Modes ------------------------------------------------------------------------------------

def eval_accuracy(
    model_path: str,
    fold: str = "B",
    limit: int | None = None,
    max_new_tokens: int = 256,
    baseline_path: Path | None = None,
    load_in_4bit: bool = False,
    exec_python: Path | None = None,
    exec_timeout: int = 60,
    batch_size: int = 8,
    workers: int | None = None,
    shots: int = 0,
    model_tag: str | None = None,
    subset: str | None = None,
    retrieve: str | None = None,
):
    """Accuracy mode: batched greedy generation, then parallel tests. Stores raw outputs.

    `subset="val"` (P2.8): evaluate the frozen validation subset of fold A instead of a whole fold. Results go to
    `eval_results/val/` (never the leaderboard), with split fold `A-val`, so they can't be mixed with fold-B runs.

    `shots` > 0: few-shot prompting with that many examples from the train fold (the other fold)."""
    assert retrieve in (None, "bm25"), f"unknown retriever {retrieve!r}"
    assert not retrieve or shots, "--retrieve needs --shots K"
    model_tag = model_tag or (Path(model_path).name + (f"-{shots}shot" if shots else "") + ("-bm25" if retrieve else ""))
    # Validate the execution env *before* loading the model: a broken env must fail loudly.
    exec_python = Path(exec_python) if exec_python else default_exec_python()
    exec_env = probe_exec_env(exec_python)
    exec_env["timeout_sec"] = exec_timeout
    print(f"Execution env: {exec_env['executable']} (Python {exec_env['python']}, "
          f"pandas {exec_env['libs']['pandas']}, numpy {exec_env['libs']['numpy']})")

    model, tokenizer, stop_token_ids = load_model(model_path, load_in_4bit)
    base_tokens_map = load_baseline_token_map(baseline_path)

    if subset == "val":
        assert fold.upper() == "A" and not shots, "--subset val is the validation subset of fold A (no few-shot)"
        indices = load_validation()
        split_info_base = {"file": VAL_PATH.name, "fold": "A-val"}
    elif subset:
        raise ValueError(f"unknown subset {subset!r}")
    else:
        indices = fold_indices(fold)
        split_info_base = {"file": SPLIT_PATH.name, "fold": fold.upper()}
    if limit:
        indices = indices[:limit]
    split_info = {**split_info_base, "n_problems": len(indices)}
    print(f"Fetching xlangai/DS-1000 {split_info['fold']} ({len(indices)} problems, {split_info['file']})...")
    ds = load_dataset("xlangai/DS-1000", split="test")
    rows = _load_rows(ds, indices)

    t0 = time.perf_counter()
    shot_rows, shot_info, per_task_shots = [], None, None
    if shots and retrieve:
        # P1.6: per-problem shots = top-k BM25 matches of the question among train-fold problems only.
        train_fold = other_fold(fold)
        train_idx = fold_indices(train_fold)
        retriever = ShotRetriever([ds[i] for i in train_idx], train_idx)
        per_task_shots = [retriever.retrieve(r["prompt"], k=shots)[::-1] for r in rows]  # most similar last
        assert not {i for ids in per_task_shots for i in ids} & set(indices), "retrieved shots leaked from the eval fold"
        shot_info = {"k": shots, "from_fold": train_fold, "retriever": "bm25", "max_chars": RETRIEVAL_MAX_CHARS,
                     "order": "most similar last"}
        print(f"Retrieval few-shot: {shots} BM25 examples per problem from fold {train_fold}")
    elif shots:
        train_fold = other_fold(fold)
        train_idx = fold_indices(train_fold)
        pos = select_shots([ds[i] for i in train_idx], k=shots, seed=SHOT_SEED)
        shot_ids = [train_idx[p] for p in pos]
        shot_rows = [ds[i] for i in shot_ids]
        assert not set(shot_ids) & set(indices), "few-shot examples leaked from the eval fold"
        shot_info = {"k": shots, "from_fold": train_fold, "seed": SHOT_SEED, "dataset_indices": shot_ids}
        print(f"Few-shot: {shots} examples from fold {train_fold}: {shot_ids}")
    if per_task_shots is not None:
        prompts = [build_ds1000_prompt(r["prompt"], shots=[ds[i] for i in ids])
                   for r, ids in zip(rows, per_task_shots)]
    else:
        prompts = [build_ds1000_prompt(r["prompt"], shots=shot_rows) for r in rows]
    gens = generate_batched(model, tokenizer, prompts, stop_token_ids, max_new_tokens, batch_size)
    gen_secs = time.perf_counter() - t0
    print(f"Generation finished in {gen_secs:.0f}s (batch size {batch_size})")

    # Free the GPU before the CPU-bound test phase.
    del model
    torch.cuda.empty_cache()

    tasks = []
    for i, (idx, row, g) in enumerate(zip(indices, rows, gens)):
        problem_id = row["metadata"].get("problem_id", idx)
        toks = g["generated_tokens"]
        delta = None
        if base_tokens_map.get(problem_id, 0) > 0:
            delta = round((toks - base_tokens_map[problem_id]) / base_tokens_map[problem_id] * 100, 2)
        tasks.append({
            "problem_index": i + 1,
            "dataset_index": idx,
            "problem_id": problem_id,
            "library": row["metadata"]["library"],
            "perturbation_type": row["metadata"].get("perturbation_type"),
            "perturbation_origin_id": row["metadata"].get("perturbation_origin_id"),
            "prompt_tokens": g["prompt_tokens"],
            "generated_tokens": toks,
            "stop_reason": g["stop_reason"],
            "token_delta_vs_base_pct": delta,
            "raw_output": g["raw_output"],
            **({"retrieved_indices": per_task_shots[i]} if per_task_shots is not None else {}),
        })

    output_dir = Path("eval_outputs") / model_tag
    score_rows(rows, tasks, output_dir, exec_python, exec_timeout, workers)
    # Put the verdict fields next to the identifying ones in the JSON (cosmetic).
    results = [{**{k: t[k] for k in ("problem_index", "dataset_index", "problem_id", "library", "passed",
                                      "status", "error_type", "exception_type")},
                **{k: v for k, v in t.items() if k not in ("passed", "status", "error_type", "exception_type",
                                                           "problem_index", "dataset_index", "problem_id",
                                                           "library")}} for t in tasks]

    pass_rate = print_scorecard(model_path, results)
    save_benchmark_json(
        model_path=model_path, split=split_info, max_new_tokens=max_new_tokens, results=results,
        baseline_path=baseline_path, exec_env=exec_env,
        extra_metadata={"precision": _precision(load_in_4bit), "batch_size": batch_size,
                        "decoding": "greedy", "generation_seconds": round(gen_secs, 1),
                        "torch": torch.__version__, "few_shot": shot_info},
        model_tag=model_tag,
        **({"eval_results_dir": Path("eval_results") / "val"} if subset else {}),
    )
    if not subset:
        generate_benchmark_report()
    return pass_rate


def rescore(json_path: Path, exec_python: Path | None = None, exec_timeout: int = 60,
            workers: int | None = None):
    """Re-run the tests on the stored raw outputs of an earlier accuracy run (e.g. after a harness
    change). No GPU or model needed. Writes a new result JSON and reports flips versus the old verdicts."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    old_tasks = data["tasks"]
    if not old_tasks or any("raw_output" not in t for t in old_tasks):
        raise SystemExit(f"{json_path} has no stored raw outputs (produced by an older harness); "
                         "it can't be re-scored. Re-run the evaluation instead.")

    exec_python = Path(exec_python) if exec_python else default_exec_python()
    exec_env = probe_exec_env(exec_python)
    exec_env["timeout_sec"] = exec_timeout
    print(f"Execution env: {exec_env['executable']} (Python {exec_env['python']})")

    meta = data["metadata"]
    ds = load_dataset("xlangai/DS-1000", split="test")
    start = meta["split_range"][0] if "split_range" in meta else 0
    indices = [t.get("dataset_index", start + t["problem_index"] - 1) for t in old_tasks]
    rows = _load_rows(ds, indices)
    for t, r in zip(old_tasks, rows):
        if r["metadata"]["library"] != t["library"] or r["metadata"].get("problem_id") != t["problem_id"]:
            raise SystemExit(f"Dataset mismatch at index {t.get('dataset_index')}: stored problem "
                             f"{t['problem_id']} ({t['library']}) != dataset {r['metadata'].get('problem_id')}")

    tasks = [dict(t) for t in old_tasks]
    for t, r in zip(tasks, rows):
        t["perturbation_type"] = r["metadata"].get("perturbation_type")
        t["perturbation_origin_id"] = r["metadata"].get("perturbation_origin_id")
    output_dir = Path("eval_outputs") / meta["model_tag"]
    score_rows(rows, tasks, output_dir, exec_python, exec_timeout, workers)

    gained = [t["problem_id"] for t, o in zip(tasks, old_tasks) if t["passed"] and not o["passed"]]
    lost = [t["problem_id"] for t, o in zip(tasks, old_tasks) if not t["passed"] and o["passed"]]
    print(f"Rescored: {sum(t['passed'] for t in old_tasks)} -> {sum(t['passed'] for t in tasks)} passed "
          f"(+{len(gained)} gained {gained}, -{len(lost)} lost {lost})")

    print_scorecard(meta["model_name_or_path"], tasks)
    save_benchmark_json(
        model_path=meta["model_name_or_path"], split=meta.get("split") or {"legacy_split_range": meta.get("split_range")},
        max_new_tokens=meta["max_new_tokens"], results=tasks,
        baseline_path=Path(meta["baseline_compared"]) if meta.get("baseline_compared") else None,
        exec_env=exec_env, model_tag=meta["model_tag"],
        extra_metadata={**{k: meta[k] for k in ("precision", "batch_size", "decoding", "generation_seconds",
                                               "torch", "few_shot") if k in meta},
                        "rescored_from": str(json_path), "original_timestamp": meta["timestamp"]},
    )
    generate_benchmark_report()


LATENCY_SEED = 0
SHOT_SEED = 0


def latency_subset(fold: str, n_problems: int) -> list[int]:
    """Fixed, reproducible latency subset: a seeded sample from the eval fold (sorted indices)."""
    import random
    idx = fold_indices(fold)
    return sorted(random.Random(LATENCY_SEED).sample(idx, min(n_problems, len(idx))))


def eval_latency(
    model_path: str,
    fold: str = "B",
    n_problems: int = 50,
    max_new_tokens: int = 256,
    load_in_4bit: bool = False,
    warmup_runs: int = 3,
):
    """Latency mode: fixed problem subset, warmup, batch size 1, streamed generation. Records TTFT, decode
    tok/s and end-to-end latency per problem plus peak VRAM. Does not run any tests."""
    model, tokenizer, stop_token_ids = load_model(model_path, load_in_4bit)
    ds = load_dataset("xlangai/DS-1000", split="test")
    indices = latency_subset(fold, n_problems)
    rows = [ds[i] for i in indices]

    def timed_generate(chat_prompt: str, new_tokens: int):
        inputs = tokenizer([chat_prompt], return_tensors="pt").to("cuda")
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        torch.cuda.reset_peak_memory_stats()
        thread = Thread(target=model.generate, kwargs=dict(
            **inputs, streamer=streamer, max_new_tokens=new_tokens, do_sample=False,
            eos_token_id=stop_token_ids))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        thread.start()
        ttft, tokens = None, 0
        for tok in streamer:
            if ttft is None and tok != "":
                ttft = time.perf_counter() - t0
            tokens += 1
        thread.join()
        torch.cuda.synchronize()
        total = time.perf_counter() - t0
        return int(inputs["input_ids"].shape[-1]), tokens, ttft if ttft is not None else total, total, \
            torch.cuda.max_memory_allocated() / (1024 ** 2)

    # Warmup on real prompts (kernel selection / allocator / cache warm), results discarded.
    for row in rows[:warmup_runs]:
        timed_generate(build_ds1000_prompt(row["prompt"]), min(max_new_tokens, 64))

    results = []
    for i, row in enumerate(rows):
        prompt_len, tokens, ttft, total, peak = timed_generate(build_ds1000_prompt(row["prompt"]), max_new_tokens)
        gen_time = max(total - ttft, 1e-6)
        tps = (tokens - 1) / gen_time if tokens > 1 else 0.0
        results.append({
            "problem_index": i + 1, "dataset_index": indices[i],
            "problem_id": row["metadata"].get("problem_id", indices[i]), "library": row["metadata"]["library"],
            "prompt_tokens": prompt_len, "generated_tokens": tokens,
            "stop_reason": "MAX_TOKENS" if tokens >= max_new_tokens else "EOS_TOKEN",
            "ttft": round(ttft, 4), "tps": round(tps, 2), "total": round(total, 4),
            "peak_vram_mb": round(peak, 1),
        })
        print(f"[{i + 1}/{len(rows)}] toks {tokens} | TTFT {ttft:.3f}s | {tps:.1f} tok/s | {total:.2f}s")

    save_latency_json(model_path, results, {
        "precision": _precision(load_in_4bit), "backend": "hf-transformers(unsloth)", "batch_size": 1,
        "decoding": "greedy", "max_new_tokens": max_new_tokens, "subset": {"file": SPLIT_PATH.name, "fold": fold.upper(), "seed": LATENCY_SEED, "dataset_indices": indices},
        "warmup_runs": warmup_runs, "torch": torch.__version__,
    })
    generate_benchmark_report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate on DS-1000 benchmark harness")
    parser.add_argument("--mode", choices=["accuracy", "latency"], default="accuracy",
                        help="accuracy: batched greedy generation + tests (default); "
                             "latency: batch-size-1 timing on a fixed subset, no tests")
    parser.add_argument("--model", type=str, default="unsloth/Qwen2.5-3B-Instruct", help="Model path or HF name to benchmark")
    parser.add_argument("--fold", type=str, default="B", choices=["A", "B"],
                        help="DS-1000 fold to evaluate on (splits/ds1000_grouped_2fold.json). Default B = "
                             "held-out fold when training on A")
    parser.add_argument("--subset", choices=["val"], default=None,
                        help="P2.8: evaluate the frozen validation subset of fold A (use with --fold A); "
                             "results go to eval_results/val/")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N problems of the fold (debugging)")
    parser.add_argument("--max_new_tokens", type=int, default=256, help="Maximum new tokens to generate")
    parser.add_argument("--batch_size", type=int, default=8, help="Generation batch size (accuracy mode)")
    parser.add_argument("--shots", type=int, default=0,
                        help="Few-shot prompting: number of DS-1000 examples taken from the train fold (default 0)")
    parser.add_argument("--retrieve", choices=["bm25"], default=None,
                        help="P1.6: with --shots K, pick each problem's K shots by BM25 similarity over the train "
                             "fold instead of the fixed seed-0 shots (run tag gets -bm25)")
    parser.add_argument("--tag", type=str, default=None,
                        help="Result name in the report (default: model dir name, plus -<k>shot with --shots)")
    parser.add_argument("--latency_problems", type=int, default=50, help="Size of the fixed latency subset")
    parser.add_argument("--baseline", type=str, default=None, help="Path to baseline benchmark JSON for token comparison")
    parser.add_argument("--load_in_4bit", action="store_true", help="Load model in 4-bit (default: 16-bit, as shipped)")
    parser.add_argument("--exec_python", type=str, default=None,
                        help="Interpreter that executes DS-1000 tests (default: $DS1000_EXEC_PYTHON or ./.venv-exec)")
    parser.add_argument("--exec_timeout", type=int, default=60, help="Per-problem test timeout in seconds")
    parser.add_argument("--workers", type=int, default=None,
                        help="Parallel test workers (default: CPU cores - 1; 1 = serial)")
    parser.add_argument("--rescore", type=str, default=None, metavar="JSON",
                        help="Re-run the tests on the stored raw outputs of an accuracy result JSON (no model needed)")
    parser.add_argument("--generate_report", action="store_true", help="Only generate BENCHMARK.md from existing JSON files")
    parser.add_argument("--keep_merged", action="store_true",
                        help="adapter-only storage: keep the on-demand rebuilt models/_tmp_<run> after exit")
    args = parser.parse_args()
    if args.keep_merged:
        os.environ["MODELQUANT_KEEP_MERGED"] = "1"

    exec_python = Path(args.exec_python) if args.exec_python else None
    if args.generate_report:
        generate_benchmark_report()
    elif args.rescore:
        rescore(Path(args.rescore), exec_python=exec_python, exec_timeout=args.exec_timeout, workers=args.workers)
    elif args.mode == "latency":
        eval_latency(args.model, fold=args.fold, n_problems=args.latency_problems,
                     max_new_tokens=args.max_new_tokens, load_in_4bit=args.load_in_4bit)
    else:
        base_path = Path(args.baseline) if args.baseline else None
        # Auto-detect baseline if comparing a fine-tuned model and no baseline was explicitly passed
        if base_path is None:
            default_base = Path("eval_results/Qwen2.5-3B-Instruct_latest.json")
            if default_base.exists() and (args.shots or "Qwen2.5-3B-Instruct" not in args.model):
                base_path = default_base
                print(f"Auto-detected baseline run: {base_path}")

        eval_accuracy(
            model_path=args.model,
            fold=args.fold,
            limit=args.limit,
            max_new_tokens=args.max_new_tokens,
            baseline_path=base_path,
            load_in_4bit=args.load_in_4bit,
            exec_python=exec_python,
            exec_timeout=args.exec_timeout,
            batch_size=args.batch_size,
            workers=args.workers,
            shots=args.shots,
            model_tag=args.tag,
            subset=args.subset,
            retrieve=args.retrieve,
        )
