# DS-1000 Benchmark Leaderboard

> Automated benchmark evaluation across Pandas, NumPy, and Scikit-Learn data science tasks.
> Harness constraints: `max_new_tokens=256`, explicit `<|im_end|>` termination, Pandas 1.x compatibility shim.

## Overall Leaderboard (Unseen Split)

| Model | Pass@1 (%) | Solved / Total | Avg Tokens | Token Δ vs Base | Avg Speed (tok/s) | Avg Latency (s) | Latency p95 (s) | Peak VRAM | Last Evaluated |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`qwen-3b-aligned-16bit`** | **20.0%** | 30/150 | 0.0 | Baseline | 25.61 | 2.17s | 2.93s | N/A | 2026-11-15 |
| **`Instruct_Aligned`** | **18.0%** | 27/150 | 49.5 | **-31.5%** | 17.29 | 3.08s | 6.01s | 2646 MB | 2026-11-16 |
| **`Qwen2.5-3B-Instruct`** | **16.0%** | 24/150 | 96.9 | Baseline | 25.66 | 4.05s | 9.14s | 2450 MB | 2026-11-16 |
| **`Instruct_Baseline`** | **15.3%** | 23/150 | 61.7 | Baseline | 18.83 | 3.80s | 10.19s | 2646 MB | 2026-11-16 |

## Failure Taxonomy & Termination Metrics

| Model | Syntax Errors | Assertion Errors | Runtime Errors | Timeouts | Natural Stop % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `qwen-3b-aligned-16bit` | 0 | 0 | 0 | 0 | 0.0% |
| `Instruct_Aligned` | 1 | 85 | 23 | 0 | 99.3% |
| `Qwen2.5-3B-Instruct` | 10 | 48 | 51 | 0 | 97.3% |
| `Instruct_Baseline` | 4 | 58 | 39 | 0 | 98.0% |

## Per-Library Performance

| Model | Library | Pass@1 (%) | Solved / Total | Avg Tokens | Avg Speed (tok/s) | Avg Latency (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `qwen-3b-aligned-16bit` | Pandas | 20.0% | 30/150 | 0.0 | 25.6 | 2.17s |
| `Instruct_Aligned` | Pandas | 18.0% | 27/150 | 49.5 | 17.3 | 3.08s |
| `Qwen2.5-3B-Instruct` | Pandas | 16.0% | 24/150 | 96.9 | 25.7 | 4.05s |
| `Instruct_Baseline` | Pandas | 15.3% | 23/150 | 61.7 | 18.8 | 3.80s |

## Evaluation Methodology
- **Evaluation Split**: Unseen `test[0:150]` of `xlangai/DS-1000` (zero overlap with training set).
- **Prompting**: ChatML `<|im_start|>user ... <|im_end|><|im_start|>assistant` with problem code context prefilled directly before `BEGIN SOLUTION`.
- **Execution Testing**: Code verified against original DS-1000 test cases with strict assertion checks.
- **Telemetry**: Real-time TTFT and tok/s tracked via `TextIteratorStreamer` with explicit `<|im_end|>` termination.

*Report generated automatically on 2026-11-16 04:40:05.*