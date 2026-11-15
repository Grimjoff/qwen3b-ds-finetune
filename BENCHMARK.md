# DS-1000 Benchmark Leaderboard

> Automated benchmark evaluation across Pandas, NumPy, and Scikit-Learn data science tasks.
> Harness constraints: `max_new_tokens=256`, explicit `<|im_end|>` termination, Pandas 1.x compatibility shim.

## Overall Leaderboard (Unseen Split)

| Model | Pass@1 (%) | Solved / Total | Avg TTFT (s) | Avg Speed (tok/s) | Avg Latency (s) | Latency p95 (s) | Last Evaluated |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`qwen-3b-aligned-16bit`** | **20.0%** | 30/150 | 0.220s | 25.61 | 2.17s | 2.93s | 2026-11-15 |
| **`Qwen2.5-3B-Instruct`** | **16.0%** | 24/150 | 0.350s | 27.00 | 3.84s | 5.18s | 2026-11-15 |
| **`Instruct_Baseline`** | **15.3%** | 23/150 | 0.400s | 18.63 | 3.82s | 5.16s | 2026-11-15 |

## Per-Library Performance

| Model | Library | Pass@1 (%) | Solved / Total | Avg Speed (tok/s) | Avg Latency (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `qwen-3b-aligned-16bit` | Pandas | 20.0% | 30/150 | 25.6 | 2.17s |
| `Qwen2.5-3B-Instruct` | Pandas | 16.0% | 24/150 | 27.0 | 3.84s |
| `Instruct_Baseline` | Pandas | 15.3% | 23/150 | 18.6 | 3.82s |

## Evaluation Methodology
- **Evaluation Split**: Unseen `test[0:150]` of `xlangai/DS-1000` (zero overlap with training set).
- **Prompting**: ChatML `<|im_start|>user ... <|im_end|><|im_start|>assistant` with problem code context prefilled directly before `BEGIN SOLUTION`.
- **Execution Testing**: Code verified against original DS-1000 test cases with strict assertion checks.
- **Telemetry**: Real-time TTFT and tok/s tracked via `TextIteratorStreamer` with explicit `<|im_end|>` termination.

*Report generated automatically on 2026-11-15 04:14:06.*