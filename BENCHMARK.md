# DS-1000 Benchmark Leaderboard

> Automated benchmark evaluation on DS-1000. Accuracy and latency are measured separately.
> Harness constraints: `max_new_tokens=256`, greedy decoding, explicit `<|im_end|>` termination, tests executed in the pinned DS-1000 environment (`requirements-exec.txt`).

## Accuracy Leaderboard (Unseen Split)

| Model | Precision | Pass@1 (%) | Solved / Total | Avg Tokens | Token Δ vs Base | Natural Stop % | Last Evaluated |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Instruct_Aligned`** | 16bit | **20.7%** | 31/150 | 44.0 | **-39.9%** | 100.0% | 2026-11-18 |
| **`qwen-3b-aligned-16bit`** | n/a | **20.0%** | 30/150 | 52.2 | **-23.5%** | 99.3% | 2026-11-16 |
| **`Qwen2.5-3B-Instruct`** | n/a | **16.0%** | 24/150 | 96.9 | Baseline | 97.3% | 2026-11-16 |
| **`Instruct_Baseline`** | n/a | **15.3%** | 23/150 | 61.7 | Baseline | 98.0% | 2026-11-16 |

## Latency (fixed subset, batch size 1)

> Only compare rows with the same precision and backend. Latency mixes "fewer tokens" with "cheaper per token"; see Avg Tokens.

| Model | Precision | Problems | Avg Tokens | TTFT p50 (s) | Decode tok/s (p50) | Latency p50 (s) | Latency p95 (s) | Peak VRAM | GPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Instruct_Aligned` | 16bit | 50 | 51.0 | 0.136 | 30.2 | 1.33 | 3.72 | 6061 MB | NVIDIA GeForce RTX 3070 |

## Failure Taxonomy

| Model | Syntax Errors | Assertion Errors | Runtime Errors | Timeouts |
| :--- | :---: | :---: | :---: | :---: |
| `Instruct_Aligned` | 2 | 83 | 34 | 0 |
| `qwen-3b-aligned-16bit` | 3 | 77 | 27 | 0 |
| `Qwen2.5-3B-Instruct` | 10 | 48 | 51 | 0 |
| `Instruct_Baseline` | 4 | 58 | 39 | 0 |

### Top exception types (failed tests)

| Model | Top exception types |
| :--- | :--- |
| `Instruct_Aligned` | AssertionError (83), ValueError (10), KeyError (8), TypeError (7), NameError (6) |
| `qwen-3b-aligned-16bit` | n/a |
| `Qwen2.5-3B-Instruct` | n/a |
| `Instruct_Baseline` | n/a |

## Per-Library Performance

| Model | Library | Pass@1 (%) | Solved / Total | Avg Tokens |
| :--- | :--- | :---: | :---: | :---: |
| `Instruct_Aligned` | Pandas | 20.7% | 31/150 | 44.0 |
| `qwen-3b-aligned-16bit` | Pandas | 20.0% | 30/150 | 52.2 |
| `Qwen2.5-3B-Instruct` | Pandas | 16.0% | 24/150 | 96.9 |
| `Instruct_Baseline` | Pandas | 15.3% | 23/150 | 61.7 |

## Evaluation Methodology
- **Evaluation Split**: Unseen `test[0:150]` of `xlangai/DS-1000` (zero overlap with training set).
- **Prompting**: ChatML `<|im_start|>user ... <|im_end|><|im_start|>assistant` with problem code context prefilled directly before `BEGIN SOLUTION`.
- **Precision**: Models are loaded in 16-bit (pass `--load_in_4bit` for 4-bit); the precision is recorded per run. Solutions are re-indented to fit the `[insert]` slot of DS-1000 `def f(...)` problems.
- **Accuracy mode**: batched greedy generation (left padding, no streamer). Raw model outputs are stored in the result JSON; `--rescore <json>` re-runs the tests on them after a harness change, without regenerating. Batched greedy can flip a few problems versus single-prompt generation through padding/batching numerics.
- **Latency mode**: fixed subset (first 50 problems by default), warmup, batch size 1, streamed generation; TTFT, decode tok/s and end-to-end latency (p50/p95) plus peak VRAM. No tests are run.
- **Execution Testing**: Code verified against original DS-1000 test cases with strict assertion checks, each problem in its own process and temp working dir (run in parallel, CPU cores - 1 workers), using a Python 3.10 interpreter pinned to the official DS-1000 library versions (pandas 1.5.3, numpy 1.26.4, ...; see `requirements-exec.txt`). Interpreter and library versions are recorded in each result JSON (`metadata.exec_env`).
- **Harness validation**: the unmodified DS-1000 reference solutions run through the same extract/fit/execute path as model outputs: **1000/1000 pass** (checked 2026-11-18; `scripts/check_references.py`), so the harness itself caps no model's score.

*Report generated automatically on 2026-11-18 04:16:50.*