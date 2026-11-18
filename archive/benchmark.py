import argparse
from unsloth import FastLanguageModel
import re
import subprocess
import tempfile
import time
import textwrap
from threading import Thread
from datasets import load_dataset
from transformers import TextIteratorStreamer
from pathlib import Path
import torch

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

    # Extract inside paired ```python ... ``` if present
    md_match = re.search(r"```(?:python)?\s*(.*?)\s*```", text, re.DOTALL)
    if md_match:
        text = md_match.group(1)

    # Strip any unpaired leading/trailing markdown fences (e.g., stray ``` at the end)
    text = re.sub(r"^\s*```(?:python)?\s*", "", text)
    text = re.sub(r"\s*```\s*$", "", text)

    # Strip DS-1000 HTML tags
    text = re.sub(r"</?code>", "", text)

    # Remove literal placeholder lines like `df = . . .` or `result = ...`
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
        
def benchmark_ds1000(model_path: str, target_libs=("Pandas", "Numpy", "Sklearn"), limit: int = 50):
    print(f"Loading model: {model_path}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=2048,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    model.generation_config.max_length = None
    warmup_inputs = tokenizer(
        ["<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"],
        return_tensors="pt"
    ).to("cuda")
    model.generate(**warmup_inputs, max_new_tokens=5, do_sample=False)
    torch.cuda.synchronize()

    print("Fetching xlangai/DS-1000 from Hugging Face...")
    ds = load_dataset("xlangai/DS-1000", split="test")
    
    # Filter to your core ML/Data Science libraries and take a deterministic slice
    filtered = [row for row in ds if row["metadata"]["library"] in target_libs][:limit]

    results = []
    for i, row in enumerate(filtered):
        lib = row["metadata"]["library"]
        # Wrap the DS-1000 prompt in Qwen's ChatML template
        chat_prompt = (build_ds1000_prompt(row['prompt']))
        inputs = tokenizer([chat_prompt], return_tensors="pt").to("cuda")
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

        thread = Thread(target=model.generate, kwargs=dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=512,
            temperature=0.0,
            do_sample=False,
        ))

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
        model_tag = Path(model_path).name
        output_dir = Path("eval_outputs") / model_tag
        passed, status = run_ds1000_test(
            prompt_text=row["prompt"],
            code_context=row["code_context"],
            solution=solution,
            raw_output=raw_output,
            save_dir=output_dir,
            file_prefix=f"{i+1:02d}_{lib}",
        )

        results.append({"passed": passed, "ttft": ttft, "tps": tps, "total": total_time})
        print(f"[{i+1}/{len(filtered)} | {lib}] {status} | TTFT: {ttft:.2f}s | TPS: {tps:.1f} | Total: {total_time:.2f}s")

    pass_rate = (sum(r["passed"] for r in results) / len(results)) * 100
    print("\n=== DS-1000 BENCHMARK SCORECARD ===")
    print(f"Model:       {model_path}")
    print(f"Pass@1:      {pass_rate:.1f}% ({sum(r['passed'] for r in results)}/{len(results)})")
    print(f"Avg TTFT:    {sum(r['ttft'] for r in results)/len(results):.3f}s")
    print(f"Avg Speed:   {sum(r['tps'] for r in results)/len(results):.2f} tok/s")
    print(f"Avg Latency: {sum(r['total'] for r in results)/len(results):.2f}s")

    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DS-1000 benchmark script")
    parser.add_argument("--model", type=str, default="unsloth/Qwen2.5-3B-Instruct", help="Model path or HF name to benchmark")
    parser.add_argument("--limit", type=int, default=50, help="Number of benchmark examples to evaluate")
    args = parser.parse_args()

    benchmark_ds1000(model_path=args.model, limit=args.limit)
