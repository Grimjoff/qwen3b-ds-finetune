# DS-1000 Benchmark Leaderboard

> Automated benchmark evaluation on DS-1000. Accuracy and latency are measured separately.
> Harness constraints: `max_new_tokens=256`, greedy decoding, explicit `<|im_end|>` termination, tests executed in the pinned DS-1000 environment (`requirements-exec.txt`).

## Accuracy Leaderboard

| Model | Precision | Pass@1 (%) | 95% CI (Wilson) | Solved / Total | Avg Tokens | Median Tokens | Avg Δ vs Base | Median Δ vs Base | Per-problem mean Δ | Natural Stop % | Harness | Last Evaluated |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`sft-mix-inline-c3b-s42`** | 16bit | **43.8%** | [39.5, 48.2] | 218/498 | 26.7 | 21.0 | -47.6% | -39.1% | **-24.5%** | 100.0% | 2026-11-18-p0 | 2026-11-25 |
| **`sft-mix-inline-q3b-s42`** | 16bit | **39.0%** | [34.8, 43.3] | 194/498 | 27.9 | 21.0 | -45.3% | -39.1% | **-25.5%** | 100.0% | 2026-11-18-p0 | 2026-11-25 |
| **`Qwen2.5-Coder-3B-Instruct`** | 16bit | **37.5%** | [33.4, 41.9] | 187/498 | 45.3 | 27.0 | -11.2% | -21.7% | **+20.0%** | 98.4% | 2026-11-18-p0 | 2026-11-18 |
| **`sft-mix-raw-q3b-s42`** | 16bit | **36.1%** | [32.0, 40.5] | 180/498 | 30.8 | 27.0 | -39.6% | -21.7% | **-12.2%** | 100.0% | 2026-11-18-p0 | 2026-11-25 |
| **`Instruct_Aligned`** | 16bit | **33.5%** | [29.5, 37.8] | 167/498 | 29.9 | 27.0 | -41.4% | -21.7% | **-12.6%** | 100.0% | 2026-11-18-p0 | 2026-11-18 |
| **`Qwen2.5-3B-Instruct`** | 16bit | **29.3%** | [25.5, 33.5] | 146/498 | 51.0 | 34.5 | – | – | Baseline | 99.6% | 2026-11-18-p0 | 2026-11-18 |
| **`Qwen2.5-3B-Instruct-3shot`** | 16bit | **29.1%** | [25.3, 33.3] | 145/498 | 123.6 | 79.0 | +142.4% | +129.0% | **+250.8%** | 73.7% | 2026-11-18-p0 | 2026-11-18 |

> Rows are sorted by point estimate, but differences of a few problems are within the CIs (see the paired comparison below). `legacy` harness = old results, not comparable. Avg/Median Δ compare the run's mean/median generated tokens with the base model's; "Per-problem mean Δ" is the average of per-problem percentage changes, which is dominated by problems where the base answered very briefly, so prefer the other two.

## Comparison vs Base Model (paired, problem by problem)

> Only runs with the same split, harness version and exec env are compared. `p` = exact two-sided McNemar test on the discordant problems; the difference CI is a paired bootstrap (10k resamples) in percentage points. 95% CIs in the leaderboard are Wilson intervals.

**Protocol:** ds1000_grouped_2fold.json fold B (498 problems), harness `2026-11-18-p0`, exec Python 3.10.11

| Model | Pass@1 (%) | 95% CI | Both | Only model | Only base | McNemar p | Δ vs base (pp) [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sft-mix-inline-c3b-s42` | 43.8 | [39.5, 48.2] | 113 | 105 | 33 | 0.000 * | +14.5 [+10.0, +18.9] |
| `sft-mix-inline-q3b-s42` | 39.0 | [34.8, 43.3] | 105 | 89 | 41 | 0.000 * | +9.6 [+5.2, +14.1] |
| `Qwen2.5-Coder-3B-Instruct` | 37.5 | [33.4, 41.9] | 113 | 74 | 33 | 0.000 * | +8.2 [+4.2, +12.2] |
| `sft-mix-raw-q3b-s42` | 36.1 | [32.0, 40.5] | 96 | 84 | 50 | 0.004 * | +6.8 [+2.2, +11.2] |
| `Instruct_Aligned` | 33.5 | [29.5, 37.8] | 94 | 73 | 52 | 0.073 | +4.2 [-0.2, +8.6] |
| `Qwen2.5-3B-Instruct` (base) | 29.3 | [25.5, 33.5] | – | – | – | – | – |
| `Qwen2.5-3B-Instruct-3shot` | 29.1 | [25.3, 33.3] | 98 | 47 | 48 | 1.000 | -0.2 [-4.0, +3.6] |

`*` = p < 0.05 (no multiple-comparison correction).

## Performance by Perturbation Type

> Origin = the original problem; Surface/Semantic = light rewrites; Difficult-Rewrite = substantially changed. A gap between Origin and Difficult-Rewrite separates memorizing from generalizing. Small cells (n < 30) are very noisy.

| Model | Perturbation type | Pass@1 (%) | 95% CI | Solved / Total |
| :--- | :--- | :---: | :---: | :---: |
| `sft-mix-inline-c3b-s42` | Difficult-Rewrite | 20.0% | [12.7, 30.0] | 16/80 |
| `sft-mix-inline-c3b-s42` | Origin | 46.9% | [40.5, 53.4] | 106/226 |
| `sft-mix-inline-c3b-s42` | Semantic | 44.0% | [35.3, 53.0] | 51/116 |
| `sft-mix-inline-c3b-s42` | Surface | 59.2% | [48.0, 69.6] | 45/76 |
| `sft-mix-inline-q3b-s42` | Difficult-Rewrite | 10.0% | [5.2, 18.5] | 8/80 |
| `sft-mix-inline-q3b-s42` | Origin | 46.0% | [39.6, 52.5] | 104/226 |
| `sft-mix-inline-q3b-s42` | Semantic | 37.1% | [28.8, 46.1] | 43/116 |
| `sft-mix-inline-q3b-s42` | Surface | 51.3% | [40.3, 62.2] | 39/76 |
| `Qwen2.5-Coder-3B-Instruct` | Difficult-Rewrite | 17.5% | [10.7, 27.3] | 14/80 |
| `Qwen2.5-Coder-3B-Instruct` | Origin | 45.1% | [38.8, 51.6] | 102/226 |
| `Qwen2.5-Coder-3B-Instruct` | Semantic | 40.5% | [32.0, 49.6] | 47/116 |
| `Qwen2.5-Coder-3B-Instruct` | Surface | 31.6% | [22.2, 42.7] | 24/76 |
| `sft-mix-raw-q3b-s42` | Difficult-Rewrite | 10.0% | [5.2, 18.5] | 8/80 |
| `sft-mix-raw-q3b-s42` | Origin | 42.0% | [35.8, 48.6] | 95/226 |
| `sft-mix-raw-q3b-s42` | Semantic | 36.2% | [28.0, 45.3] | 42/116 |
| `sft-mix-raw-q3b-s42` | Surface | 46.0% | [35.3, 57.2] | 35/76 |
| `Instruct_Aligned` | Difficult-Rewrite | 6.2% | [2.7, 13.8] | 5/80 |
| `Instruct_Aligned` | Origin | 40.3% | [34.1, 46.8] | 91/226 |
| `Instruct_Aligned` | Semantic | 31.9% | [24.1, 40.8] | 37/116 |
| `Instruct_Aligned` | Surface | 44.7% | [34.1, 55.9] | 34/76 |
| `Qwen2.5-3B-Instruct` | Difficult-Rewrite | 12.5% | [6.9, 21.5] | 10/80 |
| `Qwen2.5-3B-Instruct` | Origin | 39.4% | [33.2, 45.9] | 89/226 |
| `Qwen2.5-3B-Instruct` | Semantic | 30.2% | [22.6, 39.1] | 35/116 |
| `Qwen2.5-3B-Instruct` | Surface | 15.8% | [9.3, 25.6] | 12/76 |
| `Qwen2.5-3B-Instruct-3shot` | Difficult-Rewrite | 15.0% | [8.8, 24.4] | 12/80 |
| `Qwen2.5-3B-Instruct-3shot` | Origin | 36.3% | [30.3, 42.7] | 82/226 |
| `Qwen2.5-3B-Instruct-3shot` | Semantic | 28.4% | [21.0, 37.2] | 33/116 |
| `Qwen2.5-3B-Instruct-3shot` | Surface | 23.7% | [15.5, 34.4] | 18/76 |

## Latency (fixed subset, batch size 1)

> Only compare rows with the same precision and backend. Latency mixes "fewer tokens" with "cheaper per token"; see Avg Tokens.

| Model | Precision | Problems | Avg Tokens | TTFT p50 (s) | Decode tok/s (p50) | Latency mean (s) | Latency p50 (s) | Latency p95 (s) | Peak VRAM | GPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Instruct_Aligned` | 16bit | 50 | 30.0 | 0.136 | 32.5 | 1.05 | 1.04 | 1.76 | 6109 MB | NVIDIA GeForce RTX 3070 |
| `Qwen2.5-3B-Instruct` | 16bit | 50 | 48.0 | 0.158 | 32.8 | 1.65 | 0.99 | 5.56 | 6109 MB | NVIDIA GeForce RTX 3070 |

## Failure Taxonomy

| Model | Syntax Errors | Assertion Errors | Runtime Errors | Timeouts |
| :--- | :---: | :---: | :---: | :---: |
| `sft-mix-inline-c3b-s42` | 1 | 170 | 109 | 0 |
| `sft-mix-inline-q3b-s42` | 1 | 185 | 118 | 0 |
| `Qwen2.5-Coder-3B-Instruct` | 7 | 199 | 105 | 0 |
| `sft-mix-raw-q3b-s42` | 0 | 195 | 123 | 0 |
| `Instruct_Aligned` | 1 | 216 | 114 | 0 |
| `Qwen2.5-3B-Instruct` | 6 | 182 | 164 | 0 |
| `Qwen2.5-3B-Instruct-3shot` | 78 | 177 | 98 | 0 |

### Top exception types (failed tests)

| Model | Top exception types |
| :--- | :--- |
| `sft-mix-inline-c3b-s42` | AssertionError (170), ValueError (37), AttributeError (16), NameError (14), TypeError (12) |
| `sft-mix-inline-q3b-s42` | AssertionError (185), ValueError (28), NameError (23), TypeError (21), AttributeError (11) |
| `Qwen2.5-Coder-3B-Instruct` | AssertionError (199), NameError (29), ValueError (25), TypeError (22), AttributeError (13) |
| `sft-mix-raw-q3b-s42` | AssertionError (195), TypeError (30), ValueError (30), NameError (21), AttributeError (11) |
| `Instruct_Aligned` | AssertionError (216), TypeError (30), ValueError (29), AttributeError (15), KeyError (12) |
| `Qwen2.5-3B-Instruct` | AssertionError (182), NameError (49), ValueError (32), TypeError (28), KeyError (27) |
| `Qwen2.5-3B-Instruct-3shot` | AssertionError (177), SyntaxError (78), NameError (27), ValueError (25), TypeError (16) |

## Per-Library Performance

| Model | Library | Pass@1 (%) | Solved / Total | Avg Tokens |
| :--- | :--- | :---: | :---: | :---: |
| `sft-mix-inline-c3b-s42` | Pandas | 31.0% | 45/145 | 31.3 |
| `sft-mix-inline-c3b-s42` | Numpy | 50.0% | 55/110 | 22.3 |
| `sft-mix-inline-c3b-s42` | Matplotlib | 58.4% | 45/77 | 26.1 |
| `sft-mix-inline-c3b-s42` | Tensorflow | 63.6% | 14/22 | 23.6 |
| `sft-mix-inline-c3b-s42` | Scipy | 41.5% | 22/53 | 27.2 |
| `sft-mix-inline-c3b-s42` | Sklearn | 38.6% | 22/57 | 28.6 |
| `sft-mix-inline-c3b-s42` | Pytorch | 44.1% | 15/34 | 20.3 |
| `sft-mix-inline-q3b-s42` | Pandas | 24.8% | 36/145 | 32.4 |
| `sft-mix-inline-q3b-s42` | Numpy | 47.3% | 52/110 | 21.5 |
| `sft-mix-inline-q3b-s42` | Matplotlib | 59.7% | 46/77 | 26.1 |
| `sft-mix-inline-q3b-s42` | Tensorflow | 50.0% | 11/22 | 22.4 |
| `sft-mix-inline-q3b-s42` | Scipy | 30.2% | 16/53 | 35.1 |
| `sft-mix-inline-q3b-s42` | Sklearn | 35.1% | 20/57 | 31.8 |
| `sft-mix-inline-q3b-s42` | Pytorch | 38.2% | 13/34 | 19.8 |
| `Qwen2.5-Coder-3B-Instruct` | Pandas | 27.6% | 40/145 | 40.6 |
| `Qwen2.5-Coder-3B-Instruct` | Numpy | 43.6% | 48/110 | 35.4 |
| `Qwen2.5-Coder-3B-Instruct` | Matplotlib | 59.7% | 46/77 | 37.0 |
| `Qwen2.5-Coder-3B-Instruct` | Tensorflow | 54.5% | 12/22 | 37.3 |
| `Qwen2.5-Coder-3B-Instruct` | Scipy | 28.3% | 15/53 | 78.9 |
| `Qwen2.5-Coder-3B-Instruct` | Sklearn | 28.1% | 16/57 | 66.0 |
| `Qwen2.5-Coder-3B-Instruct` | Pytorch | 29.4% | 10/34 | 34.8 |
| `sft-mix-raw-q3b-s42` | Pandas | 21.4% | 31/145 | 37.5 |
| `sft-mix-raw-q3b-s42` | Numpy | 43.6% | 48/110 | 24.8 |
| `sft-mix-raw-q3b-s42` | Matplotlib | 58.4% | 45/77 | 25.8 |
| `sft-mix-raw-q3b-s42` | Tensorflow | 54.5% | 12/22 | 26.7 |
| `sft-mix-raw-q3b-s42` | Scipy | 30.2% | 16/53 | 36.6 |
| `sft-mix-raw-q3b-s42` | Sklearn | 28.1% | 16/57 | 33.5 |
| `sft-mix-raw-q3b-s42` | Pytorch | 35.3% | 12/34 | 21.9 |
| `Instruct_Aligned` | Pandas | 15.9% | 23/145 | 37.0 |
| `Instruct_Aligned` | Numpy | 41.8% | 46/110 | 24.6 |
| `Instruct_Aligned` | Matplotlib | 55.8% | 43/77 | 26.3 |
| `Instruct_Aligned` | Tensorflow | 45.5% | 10/22 | 26.4 |
| `Instruct_Aligned` | Scipy | 32.1% | 17/53 | 31.9 |
| `Instruct_Aligned` | Sklearn | 35.1% | 20/57 | 31.6 |
| `Instruct_Aligned` | Pytorch | 23.5% | 8/34 | 20.8 |
| `Qwen2.5-3B-Instruct` | Pandas | 22.1% | 32/145 | 63.2 |
| `Qwen2.5-3B-Instruct` | Numpy | 33.6% | 37/110 | 38.4 |
| `Qwen2.5-3B-Instruct` | Matplotlib | 50.6% | 39/77 | 38.3 |
| `Qwen2.5-3B-Instruct` | Tensorflow | 31.8% | 7/22 | 39.7 |
| `Qwen2.5-3B-Instruct` | Scipy | 24.5% | 13/53 | 69.0 |
| `Qwen2.5-3B-Instruct` | Sklearn | 15.8% | 9/57 | 57.1 |
| `Qwen2.5-3B-Instruct` | Pytorch | 26.5% | 9/34 | 37.9 |
| `Qwen2.5-3B-Instruct-3shot` | Pandas | 16.6% | 24/145 | 174.9 |
| `Qwen2.5-3B-Instruct-3shot` | Numpy | 40.9% | 45/110 | 109.4 |
| `Qwen2.5-3B-Instruct-3shot` | Matplotlib | 50.6% | 39/77 | 41.0 |
| `Qwen2.5-3B-Instruct-3shot` | Tensorflow | 31.8% | 7/22 | 69.1 |
| `Qwen2.5-3B-Instruct-3shot` | Scipy | 20.8% | 11/53 | 172.7 |
| `Qwen2.5-3B-Instruct-3shot` | Sklearn | 14.0% | 8/57 | 144.1 |
| `Qwen2.5-3B-Instruct-3shot` | Pytorch | 32.4% | 11/34 | 62.4 |

## Evaluation Methodology
- **Evaluation Split**: family-grouped folds of `xlangai/DS-1000` (`splits/ds1000_grouped_2fold.json`); no `(library, perturbation_origin_id)` family appears in both train and eval. DS-1000 is used for in-domain adaptation, not as an unseen benchmark.
- **Prompting**: ChatML `<|im_start|>user ... <|im_end|><|im_start|>assistant` with problem code context prefilled directly before `BEGIN SOLUTION`.
- **Precision**: Models are loaded in 16-bit (pass `--load_in_4bit` for 4-bit); the precision is recorded per run. Solutions are re-indented to fit the `[insert]` slot of DS-1000 `def f(...)` problems.
- **Accuracy mode**: batched greedy generation (left padding, no streamer). Raw model outputs are stored in the result JSON; `--rescore <json>` re-runs the tests on them after a harness change, without regenerating. Batched greedy can flip a few problems versus single-prompt generation through padding/batching numerics.
- **Latency mode**: fixed subset (seeded random sample of 50 problems from the eval fold, B by default), warmup, batch size 1, streamed generation; TTFT, decode tok/s and end-to-end latency (p50/p95) plus peak VRAM. No tests are run.
- **Execution Testing**: Code verified against original DS-1000 test cases with strict assertion checks, each problem in its own process and temp working dir (run in parallel, CPU cores - 1 workers), using a Python 3.10 interpreter pinned to the official DS-1000 library versions (pandas 1.5.3, numpy 1.26.4, ...; see `requirements-exec.txt`). Interpreter and library versions are recorded in each result JSON (`metadata.exec_env`).
- **Harness validation**: the unmodified DS-1000 reference solutions run through the same extract/fit/execute path as model outputs: **1000/1000 pass** (checked 2026-11-18; `scripts/check_references.py`), so the harness itself caps no model's score.

*Report generated automatically on 2026-11-25 09:41:17.*