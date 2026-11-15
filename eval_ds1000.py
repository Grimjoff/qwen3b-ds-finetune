from unsloth import FastLanguageModel
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import textwrap
from threading import Thread
import time

import numpy as np
import torch
from datasets import load_dataset
from transformers import TextIteratorStreamer


def build_ds1000_prompt(raw_prompt: str) -> str:
    """Places the problem in the user turn and prefills the code context into the assistant turn."""
    if "\nA:\n" in raw_prompt:
        problem_part, code_part = raw_prompt.split("\nA:\n", 1)
    elif "<code>" in raw_prompt:
        idx = raw_prompt.index("<code>")
        problem_part, code_part = raw_prompt[:idx], raw_prompt[idx:]
    else:
        problem_part, code_part = raw_prompt, ""

    # Strip trailing <code> tag after BEGIN SOLUTION so the model outputs raw Python
    code_part = re.sub(r"BEGIN SOLUTION\s*<code>\s*$", "BEGIN SOLUTION\n", code_part.strip())

    return (
        f"<|im_start|>system\nYou are an expert Python data science assistant. "
        f"Continue the code directly after BEGIN SOLUTION. Output only executable Python code.<|im_end|>\n"
        f"<|im_start|>user\n{problem_part.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n{code_part}\n"
    )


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


def run_ds1000_test(
    prompt_text: str,
    code_context: str,
    solution: str,
    raw_output: str,
    save_dir: Path,
    file_prefix: str,
    timeout: int = 15,
) -> tuple[bool, str]:
    """Saves prompt, commented preview, Pandas 1.x shim, grader, and any failure traceback."""
    save_dir.mkdir(parents=True, exist_ok=True)

    safe_prompt = prompt_text.replace('"""', "'''")
    safe_solution = solution.replace('"""', "'''")
    commented_solution = "\n".join(f"# {line}" for line in solution.splitlines())

    pandas_compat_shim = (
        "import pandas as pd\n"
        "if not hasattr(pd.DataFrame, 'append'):\n"
        "    pd.DataFrame.append = pd.DataFrame._append\n"
        "if not hasattr(pd.Series, 'append'):\n"
        "    pd.Series.append = pd.Series._append\n"
    )

    full_script = f'''"""
=== ORIGINAL DS-1000 PROMPT ===
{safe_prompt}
"""

# === MODEL GENERATED SOLUTION (PREVIEW ONLY - EXECUTED BELOW) ===
{commented_solution}
# === END MODEL SOLUTION ===


# === PANDAS 1.X COMPATIBILITY SHIM ===
{pandas_compat_shim}

# === DS-1000 TEST HARNESS ===
{code_context}

if __name__ == "__main__":
    extracted_solution = r"""{safe_solution}"""
    test_execution(extracted_solution)
    if "test_string" in globals():
        test_string(extracted_solution)
'''

    script_path = save_dir / f"{file_prefix}.py"
    script_path.write_text(full_script, encoding="utf-8")

    try:
        res = subprocess.run(["python", str(script_path)], capture_output=True, text=True, timeout=timeout)
        if res.returncode == 0:
            script_path.rename(save_dir / f"{file_prefix}_PASS.py")
            return True, "PASS"

        err_block = "\n\n# === FAILURE TRACEBACK ===\n" + "\n".join(
            f"# {line}" for line in res.stderr.strip().splitlines()
        )
        script_path.write_text(full_script + err_block, encoding="utf-8")

        err_lines = res.stderr.strip().splitlines()
        err_msg = err_lines[-1] if err_lines else "FAIL"
        script_path.rename(save_dir / f"{file_prefix}_FAIL.py")
        return False, err_msg
    except subprocess.TimeoutExpired:
        script_path.rename(save_dir / f"{file_prefix}_TIMEOUT.py")
        return False, "TIMEOUT"


def save_benchmark_json(
    model_path: str,
    split_range: tuple[int, int],
    max_new_tokens: int,
    results: list[dict],
    eval_results_dir: Path = Path("eval_results"),
) -> Path:
    eval_results_dir.mkdir(parents=True, exist_ok=True)
    model_tag = Path(model_path).name
    timestamp_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
    iso_timestamp = datetime.now().isoformat()

    latencies = [r["total"] for r in results]
    ttfts = [r["ttft"] for r in results]
    tps_list = [r["tps"] for r in results]
    pass_count = sum(1 for r in results if r["passed"])
    total_count = len(results)
    pass_rate = (pass_count / total_count * 100) if total_count > 0 else 0.0

    # Group by library
    lib_data = {}
    for r in results:
        lib = r["library"]
        if lib not in lib_data:
            lib_data[lib] = {"passed": 0, "total": 0, "latencies": [], "tps": []}
        lib_data[lib]["total"] += 1
        if r["passed"]:
            lib_data[lib]["passed"] += 1
        lib_data[lib]["latencies"].append(r["total"])
        lib_data[lib]["tps"].append(r["tps"])

    per_library = {}
    for lib, data in lib_data.items():
        per_library[lib] = {
            "passed": data["passed"],
            "total": data["total"],
            "pass_rate_pct": round(data["passed"] / data["total"] * 100, 2),
            "avg_latency_sec": round(float(np.mean(data["latencies"])), 4),
            "avg_speed_tps": round(float(np.mean(data["tps"])), 2),
        }

    benchmark_record = {
        "metadata": {
            "model_name_or_path": model_path,
            "model_tag": model_tag,
            "timestamp": iso_timestamp,
            "split_range": list(split_range),
            "total_evaluated": total_count,
            "max_new_tokens": max_new_tokens,
            "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "summary": {
            "pass_at_1_pct": round(pass_rate, 2),
            "passed_count": pass_count,
            "total_count": total_count,
            "avg_ttft_sec": round(float(np.mean(ttfts)), 4),
            "avg_speed_tps": round(float(np.mean(tps_list)), 2),
            "avg_latency_sec": round(float(np.mean(latencies)), 4),
            "latency_p50_sec": round(float(np.percentile(latencies, 50)), 4),
            "latency_p95_sec": round(float(np.percentile(latencies, 95)), 4),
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


def generate_benchmark_report(
    eval_results_dir: Path = Path("eval_results"),
    output_md_path: Path = Path("BENCHMARK.md"),
):
    """Scans all JSON results in eval_results_dir and compiles BENCHMARK.md."""
    if not eval_results_dir.exists():
        print(f"No results directory found at {eval_results_dir}")
        return

    # Pick the latest run per model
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

    # Fall back to *_latest.json if no timestamped files exist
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
        "> Harness constraints: `max_new_tokens=256`, explicit `<|im_end|>` termination, Pandas 1.x compatibility shim.",
        "",
        "## Overall Leaderboard (Unseen Split)",
        "",
        "| Model | Pass@1 (%) | Solved / Total | Avg TTFT (s) | Avg Speed (tok/s) | Avg Latency (s) | Latency p95 (s) | Last Evaluated |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for run in sorted_models:
        meta = run["metadata"]
        summ = run["summary"]
        ts_display = meta["timestamp"].split("T")[0] if "T" in meta["timestamp"] else meta["timestamp"][:10]
        row = (
            f"| **`{meta['model_tag']}`** "
            f"| **{summ['pass_at_1_pct']:.1f}%** "
            f"| {summ['passed_count']}/{summ['total_count']} "
            f"| {summ['avg_ttft_sec']:.3f}s "
            f"| {summ['avg_speed_tps']:.2f} "
            f"| {summ['avg_latency_sec']:.2f}s "
            f"| {summ.get('latency_p95_sec', 0.0):.2f}s "
            f"| {ts_display} |"
        )
        lines.append(row)

    lines.extend([
        "",
        "## Per-Library Performance",
        "",
        "| Model | Library | Pass@1 (%) | Solved / Total | Avg Speed (tok/s) | Avg Latency (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ])

    for run in sorted_models:
        tag = run["metadata"]["model_tag"]
        for lib, data in run.get("per_library", {}).items():
            lines.append(
                f"| `{tag}` | {lib} | {data['pass_rate_pct']:.1f}% | {data['passed']}/{data['total']} | {data['avg_speed_tps']:.1f} | {data['avg_latency_sec']:.2f}s |"
            )

    lines.extend([
        "",
        "## Evaluation Methodology",
        "- **Evaluation Split**: Unseen `test[0:150]` of `xlangai/DS-1000` (zero overlap with training set).",
        "- **Prompting**: ChatML `<|im_start|>user ... <|im_end|><|im_start|>assistant` with problem code context prefilled directly before `BEGIN SOLUTION`.",
        "- **Execution Testing**: Code verified against original DS-1000 test cases with strict assertion checks.",
        "- **Telemetry**: Real-time TTFT and tok/s tracked via `TextIteratorStreamer` with explicit `<|im_end|>` termination.",
        "",
        f"*Report generated automatically on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}.*",
    ])

    output_md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Updated benchmark report: {output_md_path.resolve()}")


def benchmark_ds1000(model_path: str, split_range=(0, 150), max_new_tokens: int = 256):
    print(f"Loading model: {model_path}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=2048,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)

    # Disable max_length cap in generation config as requested
    model.generation_config.max_length = None

    stop_token_ids = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")]
    if tokenizer.convert_tokens_to_ids("<|endoftext|>") is not None:
        stop_token_ids.append(tokenizer.convert_tokens_to_ids("<|endoftext|>"))
    stop_token_ids = list(set(tid for tid in stop_token_ids if tid is not None))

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
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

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

        if ttft is None:
            ttft = total_time

        gen_time = max(total_time - ttft, 1e-6)
        tps = (tokens - 1) / gen_time if tokens > 1 else 0.0

        solution = extract_solution(raw_output)
        file_prefix = f"{i+1:03d}_{lib}_p{problem_id}"
        passed, status = run_ds1000_test(
            prompt_text=row["prompt"],
            code_context=row["code_context"],
            solution=solution,
            raw_output=raw_output,
            save_dir=output_dir,
            file_prefix=file_prefix,
        )

        results.append({
            "problem_index": i + 1,
            "problem_id": problem_id,
            "library": lib,
            "passed": passed,
            "status": status,
            "ttft": round(ttft, 4),
            "tps": round(tps, 2),
            "total": round(total_time, 4),
        })
        print(f"[{i+1}/{len(eval_slice)} | {lib}] {status} | TTFT: {ttft:.2f}s | TPS: {tps:.1f} | Total: {total_time:.2f}s")

    pass_count = sum(1 for r in results if r["passed"])
    pass_rate = (pass_count / len(results)) * 100
    print("\n=== DS-1000 BENCHMARK SCORECARD ===")
    print(f"Model:       {model_path}")
    print(f"Pass@1:      {pass_rate:.1f}% ({pass_count}/{len(results)})")
    print(f"Avg TTFT:    {sum(r['ttft'] for r in results)/len(results):.3f}s")
    print(f"Avg Speed:   {sum(r['tps'] for r in results)/len(results):.2f} tok/s")
    print(f"Avg Latency: {sum(r['total'] for r in results)/len(results):.2f}s")

    # Save structured JSON
    save_benchmark_json(
        model_path=model_path,
        split_range=split_range,
        max_new_tokens=max_new_tokens,
        results=results,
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
    parser.add_argument("--generate_report", action="store_true", help="Only generate BENCHMARK.md from existing JSON files")
    args = parser.parse_args()

    if args.generate_report:
        generate_benchmark_report()
    else:
        benchmark_ds1000(
            model_path=args.model,
            split_range=(args.start, args.start + args.limit),
            max_new_tokens=args.max_new_tokens,
        )
