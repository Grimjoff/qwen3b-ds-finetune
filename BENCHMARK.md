# DS-1000 Benchmark Leaderboard

> Automated benchmark evaluation on DS-1000. Accuracy and latency are measured separately.
> Harness constraints: `max_new_tokens=256`, greedy decoding, explicit `<|im_end|>` termination, tests executed in the pinned DS-1000 environment (`requirements-exec.txt`).

## Accuracy Leaderboard

| Model | Precision | Pass@1 (%) | 95% CI (Wilson) | Solved / Total | Avg Tokens | Median Tokens | Avg Δ vs Base | Median Δ vs Base | Per-problem mean Δ | Natural Stop % | Harness | Last Evaluated |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`sft-mix-inline-c3b-s1`** | 16bit | **45.8%** | [41.5, 50.2] | 228/498 | 28.0 | 22.0 | -45.1% | -36.2% | **-21.5%** | 100.0% | 2026-11-18-p0 | 2026-11-26 |
| **`sft-ds-inline-c3b-s42`** | 16bit | **44.6%** | [40.3, 49.0] | 222/498 | 26.8 | 21.0 | -47.5% | -39.1% | **-21.8%** | 100.0% | 2026-11-18-p0 | 2026-11-26 |
| **`sft-mix-inline-c3b-s2`** | 16bit | **44.6%** | [40.3, 49.0] | 222/498 | 27.6 | 21.5 | -45.9% | -37.7% | **-20.7%** | 100.0% | 2026-11-18-p0 | 2026-11-26 |
| **`sft-mix-sizematched-inline-c3b-s42`** | 16bit | **44.0%** | [39.7, 48.4] | 219/498 | 26.0 | 21.0 | -49.0% | -39.1% | **-23.1%** | 100.0% | 2026-11-18-p0 | 2026-11-26 |
| **`sft-mix-inline-c3b-s42`** | 16bit | **43.8%** | [39.5, 48.2] | 218/498 | 26.7 | 21.0 | -47.6% | -39.1% | **-24.5%** | 100.0% | 2026-11-18-p0 | 2026-11-25 |
| **`sft-mix-nonumpy-inline-c3b-s42`** | 16bit | **43.4%** | [39.1, 47.8] | 216/498 | 28.0 | 22.0 | -45.1% | -36.2% | **-21.5%** | 99.8% | 2026-11-18-p0 | 2026-11-26 |
| **`rft-mix-c3b-s42`** | 16bit | **41.8%** | [37.5, 46.1] | 208/498 | 30.8 | 21.0 | -39.6% | -39.1% | **-18.3%** | 99.6% | 2026-11-18-p0 | 2026-11-26 |
| **`sft-mix-inline-q3b-s42`** | 16bit | **39.0%** | [34.8, 43.3] | 194/498 | 27.9 | 21.0 | -45.3% | -39.1% | **-25.5%** | 100.0% | 2026-11-18-p0 | 2026-11-25 |
| **`Qwen2.5-Coder-3B-Instruct`** | 16bit | **37.5%** | [33.4, 41.9] | 187/498 | 45.3 | 27.0 | -11.2% | -21.7% | **+20.0%** | 98.4% | 2026-11-18-p0 | 2026-11-18 |
| **`sft-dsonlyx3-inline-c3b-s42`** | 16bit | **37.4%** | [33.2, 41.7] | 186/498 | 32.2 | 23.0 | -36.9% | -33.3% | **-11.9%** | 99.8% | 2026-11-18-p0 | 2026-11-26 |
| **`sft-mix-raw-q3b-s42`** | 16bit | **36.1%** | [32.0, 40.5] | 180/498 | 30.8 | 27.0 | -39.6% | -21.7% | **-12.2%** | 100.0% | 2026-11-18-p0 | 2026-11-25 |
| **`Instruct_Aligned`** | 16bit | **33.5%** | [29.5, 37.8] | 167/498 | 29.9 | 27.0 | -41.4% | -21.7% | **-12.6%** | 100.0% | 2026-11-18-p0 | 2026-11-18 |
| **`Qwen2.5-3B-Instruct-3shot`** | 16bit | **29.7%** | [25.9, 33.9] | 148/498 | 158.0 | 79.0 | +209.8% | +129.0% | **+324.0%** | 100.0% | 2026-11-18-p0 | 2026-11-25 |
| **`Qwen2.5-3B-Instruct`** | 16bit | **29.3%** | [25.5, 33.5] | 146/498 | 51.0 | 34.5 | – | – | Baseline | 99.6% | 2026-11-18-p0 | 2026-11-18 |
| **`Qwen2.5-3B-Instruct-3shot-bm25`** | 16bit | **28.7%** | [24.9, 32.8] | 143/498 | 183.9 | 150.5 | +260.6% | +336.2% | **+431.3%** | 100.0% | 2026-11-18-p0 | 2026-11-25 |

> Rows are sorted by point estimate, but differences of a few problems are within the CIs (see the paired comparison below). `legacy` harness = old results, not comparable. Avg/Median Δ compare the run's mean/median generated tokens with the base model's; "Per-problem mean Δ" is the average of per-problem percentage changes, which is dominated by problems where the base answered very briefly, so prefer the other two.

## Comparison vs Base Model (paired, problem by problem)

> Only runs with the same split, harness version and exec env are compared. `p` = exact two-sided McNemar test on the discordant problems; the difference CI is a paired bootstrap (10k resamples) in percentage points. 95% CIs in the leaderboard are Wilson intervals.

**Protocol:** ds1000_grouped_2fold.json fold B (498 problems), harness `2026-11-18-p0`, exec Python 3.10.11

| Model | Pass@1 (%) | 95% CI | Both | Only model | Only base | McNemar p | Δ vs base (pp) [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sft-mix-inline-c3b-s1` | 45.8 | [41.5, 50.2] | 116 | 112 | 30 | 0.000 * | +16.5 [+12.0, +20.9] |
| `sft-ds-inline-c3b-s42` | 44.6 | [40.3, 49.0] | 116 | 106 | 30 | 0.000 * | +15.3 [+10.8, +19.7] |
| `sft-mix-inline-c3b-s2` | 44.6 | [40.3, 49.0] | 117 | 105 | 29 | 0.000 * | +15.3 [+10.8, +19.5] |
| `sft-mix-sizematched-inline-c3b-s42` | 44.0 | [39.7, 48.4] | 114 | 105 | 32 | 0.000 * | +14.7 [+10.2, +19.1] |
| `sft-mix-inline-c3b-s42` | 43.8 | [39.5, 48.2] | 113 | 105 | 33 | 0.000 * | +14.5 [+10.0, +18.9] |
| `sft-mix-nonumpy-inline-c3b-s42` | 43.4 | [39.1, 47.8] | 117 | 99 | 29 | 0.000 * | +14.1 [+9.8, +18.5] |
| `rft-mix-c3b-s42` | 41.8 | [37.5, 46.1] | 116 | 92 | 30 | 0.000 * | +12.4 [+8.2, +16.7] |
| `sft-mix-inline-q3b-s42` | 39.0 | [34.8, 43.3] | 105 | 89 | 41 | 0.000 * | +9.6 [+5.2, +14.1] |
| `Qwen2.5-Coder-3B-Instruct` | 37.5 | [33.4, 41.9] | 113 | 74 | 33 | 0.000 * | +8.2 [+4.2, +12.2] |
| `sft-dsonlyx3-inline-c3b-s42` | 37.4 | [33.2, 41.7] | 97 | 89 | 49 | 0.001 * | +8.0 [+3.4, +12.7] |
| `sft-mix-raw-q3b-s42` | 36.1 | [32.0, 40.5] | 96 | 84 | 50 | 0.004 * | +6.8 [+2.2, +11.2] |
| `Instruct_Aligned` | 33.5 | [29.5, 37.8] | 94 | 73 | 52 | 0.073 | +4.2 [-0.2, +8.6] |
| `Qwen2.5-3B-Instruct-3shot` | 29.7 | [25.9, 33.9] | 99 | 49 | 47 | 0.919 | +0.4 [-3.4, +4.2] |
| `Qwen2.5-3B-Instruct` (base) | 29.3 | [25.5, 33.5] | – | – | – | – | – |
| `Qwen2.5-3B-Instruct-3shot-bm25` | 28.7 | [24.9, 32.8] | 86 | 57 | 60 | 0.853 | -0.6 [-4.8, +3.6] |

`*` = p < 0.05 (no multiple-comparison correction).

## Performance by Perturbation Type

> Origin = the original problem; Surface/Semantic = light rewrites; Difficult-Rewrite = substantially changed. A gap between Origin and Difficult-Rewrite separates memorizing from generalizing. Small cells (n < 30) are very noisy.

| Model | Perturbation type | Pass@1 (%) | 95% CI | Solved / Total |
| :--- | :--- | :---: | :---: | :---: |
| `sft-mix-inline-c3b-s1` | Difficult-Rewrite | 20.0% | [12.7, 30.0] | 16/80 |
| `sft-mix-inline-c3b-s1` | Origin | 49.6% | [43.1, 56.0] | 112/226 |
| `sft-mix-inline-c3b-s1` | Semantic | 44.8% | [36.1, 53.9] | 52/116 |
| `sft-mix-inline-c3b-s1` | Surface | 63.2% | [51.9, 73.1] | 48/76 |
| `sft-ds-inline-c3b-s42` | Difficult-Rewrite | 22.5% | [14.7, 32.8] | 18/80 |
| `sft-ds-inline-c3b-s42` | Origin | 47.4% | [40.9, 53.8] | 107/226 |
| `sft-ds-inline-c3b-s42` | Semantic | 44.0% | [35.3, 53.0] | 51/116 |
| `sft-ds-inline-c3b-s42` | Surface | 60.5% | [49.3, 70.8] | 46/76 |
| `sft-mix-inline-c3b-s2` | Difficult-Rewrite | 20.0% | [12.7, 30.0] | 16/80 |
| `sft-mix-inline-c3b-s2` | Origin | 47.4% | [40.9, 53.8] | 107/226 |
| `sft-mix-inline-c3b-s2` | Semantic | 44.0% | [35.3, 53.0] | 51/116 |
| `sft-mix-inline-c3b-s2` | Surface | 63.2% | [51.9, 73.1] | 48/76 |
| `sft-mix-sizematched-inline-c3b-s42` | Difficult-Rewrite | 20.0% | [12.7, 30.0] | 16/80 |
| `sft-mix-sizematched-inline-c3b-s42` | Origin | 48.2% | [41.8, 54.7] | 109/226 |
| `sft-mix-sizematched-inline-c3b-s42` | Semantic | 44.0% | [35.3, 53.0] | 51/116 |
| `sft-mix-sizematched-inline-c3b-s42` | Surface | 56.6% | [45.4, 67.1] | 43/76 |
| `sft-mix-inline-c3b-s42` | Difficult-Rewrite | 20.0% | [12.7, 30.0] | 16/80 |
| `sft-mix-inline-c3b-s42` | Origin | 46.9% | [40.5, 53.4] | 106/226 |
| `sft-mix-inline-c3b-s42` | Semantic | 44.0% | [35.3, 53.0] | 51/116 |
| `sft-mix-inline-c3b-s42` | Surface | 59.2% | [48.0, 69.6] | 45/76 |
| `sft-mix-nonumpy-inline-c3b-s42` | Difficult-Rewrite | 17.5% | [10.7, 27.3] | 14/80 |
| `sft-mix-nonumpy-inline-c3b-s42` | Origin | 49.6% | [43.1, 56.0] | 112/226 |
| `sft-mix-nonumpy-inline-c3b-s42` | Semantic | 41.4% | [32.8, 50.5] | 48/116 |
| `sft-mix-nonumpy-inline-c3b-s42` | Surface | 55.3% | [44.1, 65.9] | 42/76 |
| `rft-mix-c3b-s42` | Difficult-Rewrite | 15.0% | [8.8, 24.4] | 12/80 |
| `rft-mix-c3b-s42` | Origin | 46.5% | [40.1, 53.0] | 105/226 |
| `rft-mix-c3b-s42` | Semantic | 44.8% | [36.1, 53.9] | 52/116 |
| `rft-mix-c3b-s42` | Surface | 51.3% | [40.3, 62.2] | 39/76 |
| `sft-mix-inline-q3b-s42` | Difficult-Rewrite | 10.0% | [5.2, 18.5] | 8/80 |
| `sft-mix-inline-q3b-s42` | Origin | 46.0% | [39.6, 52.5] | 104/226 |
| `sft-mix-inline-q3b-s42` | Semantic | 37.1% | [28.8, 46.1] | 43/116 |
| `sft-mix-inline-q3b-s42` | Surface | 51.3% | [40.3, 62.2] | 39/76 |
| `Qwen2.5-Coder-3B-Instruct` | Difficult-Rewrite | 17.5% | [10.7, 27.3] | 14/80 |
| `Qwen2.5-Coder-3B-Instruct` | Origin | 45.1% | [38.8, 51.6] | 102/226 |
| `Qwen2.5-Coder-3B-Instruct` | Semantic | 40.5% | [32.0, 49.6] | 47/116 |
| `Qwen2.5-Coder-3B-Instruct` | Surface | 31.6% | [22.2, 42.7] | 24/76 |
| `sft-dsonlyx3-inline-c3b-s42` | Difficult-Rewrite | 17.5% | [10.7, 27.3] | 14/80 |
| `sft-dsonlyx3-inline-c3b-s42` | Origin | 42.0% | [35.8, 48.6] | 95/226 |
| `sft-dsonlyx3-inline-c3b-s42` | Semantic | 40.5% | [32.0, 49.6] | 47/116 |
| `sft-dsonlyx3-inline-c3b-s42` | Surface | 39.5% | [29.2, 50.7] | 30/76 |
| `sft-mix-raw-q3b-s42` | Difficult-Rewrite | 10.0% | [5.2, 18.5] | 8/80 |
| `sft-mix-raw-q3b-s42` | Origin | 42.0% | [35.8, 48.6] | 95/226 |
| `sft-mix-raw-q3b-s42` | Semantic | 36.2% | [28.0, 45.3] | 42/116 |
| `sft-mix-raw-q3b-s42` | Surface | 46.0% | [35.3, 57.2] | 35/76 |
| `Instruct_Aligned` | Difficult-Rewrite | 6.2% | [2.7, 13.8] | 5/80 |
| `Instruct_Aligned` | Origin | 40.3% | [34.1, 46.8] | 91/226 |
| `Instruct_Aligned` | Semantic | 31.9% | [24.1, 40.8] | 37/116 |
| `Instruct_Aligned` | Surface | 44.7% | [34.1, 55.9] | 34/76 |
| `Qwen2.5-3B-Instruct-3shot` | Difficult-Rewrite | 16.2% | [9.7, 25.8] | 13/80 |
| `Qwen2.5-3B-Instruct-3shot` | Origin | 36.3% | [30.3, 42.7] | 82/226 |
| `Qwen2.5-3B-Instruct-3shot` | Semantic | 29.3% | [21.8, 38.2] | 34/116 |
| `Qwen2.5-3B-Instruct-3shot` | Surface | 25.0% | [16.6, 35.8] | 19/76 |
| `Qwen2.5-3B-Instruct` | Difficult-Rewrite | 12.5% | [6.9, 21.5] | 10/80 |
| `Qwen2.5-3B-Instruct` | Origin | 39.4% | [33.2, 45.9] | 89/226 |
| `Qwen2.5-3B-Instruct` | Semantic | 30.2% | [22.6, 39.1] | 35/116 |
| `Qwen2.5-3B-Instruct` | Surface | 15.8% | [9.3, 25.6] | 12/76 |
| `Qwen2.5-3B-Instruct-3shot-bm25` | Difficult-Rewrite | 8.8% | [4.3, 17.0] | 7/80 |
| `Qwen2.5-3B-Instruct-3shot-bm25` | Origin | 37.6% | [31.6, 44.1] | 85/226 |
| `Qwen2.5-3B-Instruct-3shot-bm25` | Semantic | 26.7% | [19.5, 35.4] | 31/116 |
| `Qwen2.5-3B-Instruct-3shot-bm25` | Surface | 26.3% | [17.7, 37.2] | 20/76 |

## Latency (fixed subset, batch size 1)

> Only compare rows with the same precision and backend. Latency mixes "fewer tokens" with "cheaper per token"; see Avg Tokens.

| Model | Precision | Problems | Avg Tokens | TTFT p50 (s) | Decode tok/s (p50) | Latency mean (s) | Latency p50 (s) | Latency p95 (s) | Peak VRAM | GPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Instruct_Aligned` | 16bit | 50 | 30.0 | 0.136 | 32.5 | 1.05 | 1.04 | 1.76 | 6109 MB | NVIDIA GeForce RTX 3070 |
| `Qwen2.5-3B-Instruct` | 16bit | 50 | 48.0 | 0.158 | 32.8 | 1.65 | 0.99 | 5.56 | 6109 MB | NVIDIA GeForce RTX 3070 |

## Speculative decoding (P6.1, P6.2)

> Own greedy draft/verify loop, batch size 1, `max_new_tokens=256`, harness `2026-11-18-p0`. alpha = accepted / proposed draft tokens (micro average, bootstrap CI over problems); speed-up = plain greedy latency / speculative latency (paired bootstrap; < 1 means slower). `fold` rows cover all of fold B (latency shown for every problem), `subset` rows the fixed 50-problem latency subset. Lossless mismatches = problems whose speculative output differs from plain greedy (bf16 near-ties between Unsloth's single-token decode kernel and the multi-token verify pass; deterministic, see FINDINGS.md). Source: `eval_results/spec/`, `scripts/spec_decode_bench.py`.

| Target | Draft | k | Scope (n) | alpha [95% CI] | Tokens / target pass | Latency speed-up [95% CI] | Decode tok/s p50 | Latency p50 / p95 (s) | Lossless mismatches | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Instruct_Aligned` (16bit) | Qwen2.5-0.5B-Instruct | 4 | fold (498) | 0.602 [0.584, 0.622] | 2.89 | 0.798 [0.770, 0.828] | 21.5 | 1.22/2.99 | 53/498 | 7.26 GB |
| `Instruct_Aligned` (16bit) | Qwen2.5-0.5B-Instruct | 4 | subset (50) | 0.619 [0.559, 0.680] | 2.89 | 0.823 [0.768, 0.874] | 22.6 | 1.24/2.28 | 2/50 | 7.26 GB |
| `Instruct_Aligned` (16bit) | prompt lookup | 4 | subset (50) | 0.207 [0.162, 0.259] | 1.37 | 1.234 [1.149, 1.338] | 32.2 | 0.69/1.61 | 8/50 | 6.31 GB |
| `Qwen2.5-3B-Instruct` (16bit) | Qwen2.5-0.5B-Instruct | 2 | subset (50) | 0.728 [0.689, 0.767] | 2.30 | 0.970 [0.838, 1.135] | 25.6 | 1.13/5.40 | 13/50 | 7.26 GB |
| `Qwen2.5-3B-Instruct` (16bit) | Qwen2.5-0.5B-Instruct | 4 | subset (50) | 0.603 [0.550, 0.656] | 3.06 | 0.877 [0.747, 1.028] | 22.5 | 1.24/6.85 | 17/50 | 7.26 GB |
| `Qwen2.5-3B-Instruct` (16bit) | Qwen2.5-0.5B-Instruct | 6 | subset (50) | 0.510 [0.451, 0.571] | 3.54 | 0.768 [0.644, 0.911] | 20.3 | 1.41/7.57 | 17/50 | 7.26 GB |
| `Qwen2.5-3B-Instruct` (16bit) | Qwen2.5-0.5B-Instruct | 8 | subset (50) | 0.428 [0.376, 0.485] | 3.80 | 0.667 [0.552, 0.795] | 17.2 | 1.64/8.81 | 17/50 | 7.26 GB |
| `Qwen2.5-3B-Instruct` (16bit) | Qwen2.5-1.5B-Instruct (4-bit) | 2 | subset (50) | 0.733 [0.693, 0.771] | 2.30 | 0.887 [0.763, 1.042] | 23.2 | 1.24/5.79 | 13/50 | 7.50 GB |
| `Qwen2.5-3B-Instruct` (16bit) | Qwen2.5-1.5B-Instruct (4-bit) | 4 | subset (50) | 0.597 [0.532, 0.659] | 3.06 | 0.791 [0.665, 0.933] | 20.2 | 1.44/7.55 | 17/50 | 7.50 GB |
| `Qwen2.5-3B-Instruct` (16bit) | Qwen2.5-1.5B-Instruct (4-bit) | 6 | subset (50) | 0.510 [0.450, 0.572] | 3.54 | 0.676 [0.558, 0.805] | 17.4 | 1.62/9.24 | 17/50 | 7.50 GB |
| `Qwen2.5-3B-Instruct` (16bit) | Qwen2.5-1.5B-Instruct (4-bit) | 8 | subset (50) | 0.441 [0.379, 0.506] | 3.90 | 0.596 [0.487, 0.717] | 15.4 | 1.87/9.97 | 17/50 | 7.50 GB |
| `Qwen2.5-3B-Instruct` (16bit) | prompt lookup | 2 | subset (50) | 0.276 [0.238, 0.319] | 1.31 | 1.274 [1.100, 1.517] | 32.4 | 0.86/4.52 | 12/50 | 6.31 GB |
| `Qwen2.5-3B-Instruct` (16bit) | prompt lookup | 4 | subset (50) | 0.172 [0.148, 0.200] | 1.38 | 1.257 [1.117, 1.445] | 32.8 | 0.86/4.71 | 13/50 | 6.31 GB |
| `Qwen2.5-3B-Instruct` (16bit) | prompt lookup | 6 | subset (50) | 0.124 [0.106, 0.146] | 1.41 | 1.284 [1.141, 1.465] | 33.4 | 0.83/4.66 | 13/50 | 6.31 GB |
| `Qwen2.5-3B-Instruct` (16bit) | prompt lookup | 8 | subset (50) | 0.098 [0.083, 0.116] | 1.42 | 1.301 [1.155, 1.491] | 33.0 | 0.86/4.49 | 13/50 | 6.31 GB |
| `sft-mix-inline-c3b-s42` (16bit) | Qwen2.5-0.5B-Instruct | 2 | subset (50) | 0.792 [0.752, 0.828] | 2.27 | 0.928 [0.883, 0.974] | 25.8 | 0.91/2.24 | 3/50 | 7.26 GB |
| `sft-mix-inline-c3b-s42` (16bit) | Qwen2.5-0.5B-Instruct | 4 | subset (50) | 0.670 [0.611, 0.722] | 3.02 | 0.829 [0.769, 0.890] | 23.3 | 1.01/2.54 | 4/50 | 7.26 GB |
| `sft-mix-inline-c3b-s42` (16bit) | Qwen2.5-0.5B-Instruct | 6 | subset (50) | 0.592 [0.531, 0.649] | 3.59 | 0.755 [0.698, 0.817] | 21.0 | 1.05/2.65 | 4/50 | 7.26 GB |
| `sft-mix-inline-c3b-s42` (16bit) | Qwen2.5-0.5B-Instruct | 8 | subset (50) | 0.521 [0.460, 0.580] | 3.91 | 0.658 [0.567, 0.744] | 14.8 | 1.49/3.89 | 4/50 | 7.26 GB |
| `sft-mix-inline-c3b-s42` (16bit) | Qwen2.5-1.5B-Instruct (4-bit) | 2 | subset (50) | 0.766 [0.715, 0.816] | 2.24 | 0.784 [0.741, 0.824] | 15.0 | 1.64/3.69 | 3/50 | 7.50 GB |
| `sft-mix-inline-c3b-s42` (16bit) | Qwen2.5-1.5B-Instruct (4-bit) | 4 | subset (50) | 0.670 [0.606, 0.730] | 3.00 | 0.561 [0.527, 0.597] | 11.0 | 2.39/4.51 | 4/50 | 7.50 GB |
| `sft-mix-inline-c3b-s42` (16bit) | Qwen2.5-1.5B-Instruct (4-bit) | 6 | subset (50) | 0.575 [0.511, 0.638] | 3.49 | 0.521 [0.486, 0.555] | 8.8 | 2.83/6.10 | 4/50 | 7.50 GB |
| `sft-mix-inline-c3b-s42` (16bit) | Qwen2.5-1.5B-Instruct (4-bit) | 8 | subset (50) | 0.488 [0.426, 0.555] | 3.78 | 0.473 [0.439, 0.510] | 8.9 | 2.91/5.57 | 4/50 | 7.50 GB |
| `sft-mix-inline-c3b-s42` (16bit) | prompt lookup | 2 | subset (50) | 0.377 [0.302, 0.441] | 1.39 | 1.235 [1.161, 1.316] | 31.6 | 0.71/1.46 | 3/50 | 6.31 GB |
| `sft-mix-inline-c3b-s42` (16bit) | prompt lookup | 4 | subset (50) | 0.246 [0.194, 0.298] | 1.49 | 1.318 [1.211, 1.429] | 33.0 | 0.66/1.59 | 3/50 | 6.31 GB |
| `sft-mix-inline-c3b-s42` (16bit) | prompt lookup | 6 | subset (50) | 0.181 [0.140, 0.226] | 1.53 | 1.359 [1.230, 1.508] | 32.6 | 0.63/1.57 | 3/50 | 6.31 GB |
| `sft-mix-inline-c3b-s42` (16bit) | prompt lookup | 8 | subset (50) | 0.150 [0.114, 0.192] | 1.56 | 1.380 [1.236, 1.550] | 32.9 | 0.63/1.54 | 3/50 | 6.31 GB |

## Failure Taxonomy

| Model | Syntax Errors | Assertion Errors | Runtime Errors | Timeouts |
| :--- | :---: | :---: | :---: | :---: |
| `sft-mix-inline-c3b-s1` | 2 | 175 | 93 | 0 |
| `sft-ds-inline-c3b-s42` | 1 | 179 | 96 | 0 |
| `sft-mix-inline-c3b-s2` | 1 | 174 | 101 | 0 |
| `sft-mix-sizematched-inline-c3b-s42` | 1 | 179 | 99 | 0 |
| `sft-mix-inline-c3b-s42` | 1 | 170 | 109 | 0 |
| `sft-mix-nonumpy-inline-c3b-s42` | 3 | 174 | 105 | 0 |
| `rft-mix-c3b-s42` | 5 | 176 | 109 | 0 |
| `sft-mix-inline-q3b-s42` | 1 | 185 | 118 | 0 |
| `Qwen2.5-Coder-3B-Instruct` | 7 | 199 | 105 | 0 |
| `sft-dsonlyx3-inline-c3b-s42` | 2 | 188 | 122 | 0 |
| `sft-mix-raw-q3b-s42` | 0 | 195 | 123 | 0 |
| `Instruct_Aligned` | 1 | 216 | 114 | 0 |
| `Qwen2.5-3B-Instruct-3shot` | 2 | 211 | 137 | 0 |
| `Qwen2.5-3B-Instruct` | 6 | 182 | 164 | 0 |
| `Qwen2.5-3B-Instruct-3shot-bm25` | 3 | 219 | 133 | 0 |

### Top exception types (failed tests)

| Model | Top exception types |
| :--- | :--- |
| `sft-mix-inline-c3b-s1` | AssertionError (175), ValueError (31), NameError (16), TypeError (16), AttributeError (11) |
| `sft-ds-inline-c3b-s42` | AssertionError (179), ValueError (29), NameError (18), TypeError (15), AttributeError (12) |
| `sft-mix-inline-c3b-s2` | AssertionError (174), ValueError (35), AttributeError (13), NameError (13), TypeError (11) |
| `sft-mix-sizematched-inline-c3b-s42` | AssertionError (179), ValueError (34), TypeError (19), NameError (14), AttributeError (12) |
| `sft-mix-inline-c3b-s42` | AssertionError (170), ValueError (37), AttributeError (16), NameError (14), TypeError (12) |
| `sft-mix-nonumpy-inline-c3b-s42` | AssertionError (174), ValueError (31), TypeError (18), NameError (16), AttributeError (12) |
| `rft-mix-c3b-s42` | AssertionError (176), NameError (28), ValueError (26), TypeError (23), AttributeError (8) |
| `sft-mix-inline-q3b-s42` | AssertionError (185), ValueError (28), NameError (23), TypeError (21), AttributeError (11) |
| `Qwen2.5-Coder-3B-Instruct` | AssertionError (199), NameError (29), ValueError (25), TypeError (22), AttributeError (13) |
| `sft-dsonlyx3-inline-c3b-s42` | AssertionError (188), ValueError (44), TypeError (25), AttributeError (19), NameError (12) |
| `sft-mix-raw-q3b-s42` | AssertionError (195), TypeError (30), ValueError (30), NameError (21), AttributeError (11) |
| `Instruct_Aligned` | AssertionError (216), TypeError (30), ValueError (29), AttributeError (15), KeyError (12) |
| `Qwen2.5-3B-Instruct-3shot` | AssertionError (211), ValueError (34), NameError (32), TypeError (23), KeyError (19) |
| `Qwen2.5-3B-Instruct` | AssertionError (182), NameError (49), ValueError (32), TypeError (28), KeyError (27) |
| `Qwen2.5-3B-Instruct-3shot-bm25` | AssertionError (219), NameError (33), ValueError (26), TypeError (23), KeyError (18) |

## Per-Library Performance

| Model | Library | Pass@1 (%) | Solved / Total | Avg Tokens |
| :--- | :--- | :---: | :---: | :---: |
| `sft-mix-inline-c3b-s1` | Pandas | 30.3% | 44/145 | 32.0 |
| `sft-mix-inline-c3b-s1` | Numpy | 51.8% | 57/110 | 22.9 |
| `sft-mix-inline-c3b-s1` | Matplotlib | 59.7% | 46/77 | 27.4 |
| `sft-mix-inline-c3b-s1` | Tensorflow | 68.2% | 15/22 | 23.5 |
| `sft-mix-inline-c3b-s1` | Scipy | 43.4% | 23/53 | 30.4 |
| `sft-mix-inline-c3b-s1` | Sklearn | 50.9% | 29/57 | 32.7 |
| `sft-mix-inline-c3b-s1` | Pytorch | 41.2% | 14/34 | 20.2 |
| `sft-ds-inline-c3b-s42` | Pandas | 31.0% | 45/145 | 31.4 |
| `sft-ds-inline-c3b-s42` | Numpy | 49.1% | 54/110 | 20.9 |
| `sft-ds-inline-c3b-s42` | Matplotlib | 59.7% | 46/77 | 25.5 |
| `sft-ds-inline-c3b-s42` | Tensorflow | 68.2% | 15/22 | 23.1 |
| `sft-ds-inline-c3b-s42` | Scipy | 41.5% | 22/53 | 30.6 |
| `sft-ds-inline-c3b-s42` | Sklearn | 42.1% | 24/57 | 29.2 |
| `sft-ds-inline-c3b-s42` | Pytorch | 47.1% | 16/34 | 21.0 |
| `sft-mix-inline-c3b-s2` | Pandas | 31.7% | 46/145 | 32.3 |
| `sft-mix-inline-c3b-s2` | Numpy | 47.3% | 52/110 | 21.9 |
| `sft-mix-inline-c3b-s2` | Matplotlib | 59.7% | 46/77 | 27.6 |
| `sft-mix-inline-c3b-s2` | Tensorflow | 59.1% | 13/22 | 23.9 |
| `sft-mix-inline-c3b-s2` | Scipy | 39.6% | 21/53 | 29.8 |
| `sft-mix-inline-c3b-s2` | Sklearn | 50.9% | 29/57 | 30.5 |
| `sft-mix-inline-c3b-s2` | Pytorch | 44.1% | 15/34 | 20.3 |
| `sft-mix-sizematched-inline-c3b-s42` | Pandas | 32.4% | 47/145 | 28.8 |
| `sft-mix-sizematched-inline-c3b-s42` | Numpy | 47.3% | 52/110 | 20.5 |
| `sft-mix-sizematched-inline-c3b-s42` | Matplotlib | 59.7% | 46/77 | 27.2 |
| `sft-mix-sizematched-inline-c3b-s42` | Tensorflow | 54.5% | 12/22 | 26.0 |
| `sft-mix-sizematched-inline-c3b-s42` | Scipy | 43.4% | 23/53 | 29.9 |
| `sft-mix-sizematched-inline-c3b-s42` | Sklearn | 40.4% | 23/57 | 27.9 |
| `sft-mix-sizematched-inline-c3b-s42` | Pytorch | 47.1% | 16/34 | 19.6 |
| `sft-mix-inline-c3b-s42` | Pandas | 31.0% | 45/145 | 31.3 |
| `sft-mix-inline-c3b-s42` | Numpy | 50.0% | 55/110 | 22.3 |
| `sft-mix-inline-c3b-s42` | Matplotlib | 58.4% | 45/77 | 26.1 |
| `sft-mix-inline-c3b-s42` | Tensorflow | 63.6% | 14/22 | 23.6 |
| `sft-mix-inline-c3b-s42` | Scipy | 41.5% | 22/53 | 27.2 |
| `sft-mix-inline-c3b-s42` | Sklearn | 38.6% | 22/57 | 28.6 |
| `sft-mix-inline-c3b-s42` | Pytorch | 44.1% | 15/34 | 20.3 |
| `sft-mix-nonumpy-inline-c3b-s42` | Pandas | 31.0% | 45/145 | 32.2 |
| `sft-mix-nonumpy-inline-c3b-s42` | Numpy | 50.0% | 55/110 | 23.0 |
| `sft-mix-nonumpy-inline-c3b-s42` | Matplotlib | 57.1% | 44/77 | 26.4 |
| `sft-mix-nonumpy-inline-c3b-s42` | Tensorflow | 59.1% | 13/22 | 23.8 |
| `sft-mix-nonumpy-inline-c3b-s42` | Scipy | 43.4% | 23/53 | 32.3 |
| `sft-mix-nonumpy-inline-c3b-s42` | Sklearn | 38.6% | 22/57 | 31.6 |
| `sft-mix-nonumpy-inline-c3b-s42` | Pytorch | 41.2% | 14/34 | 19.8 |
| `rft-mix-c3b-s42` | Pandas | 29.0% | 42/145 | 30.3 |
| `rft-mix-c3b-s42` | Numpy | 50.9% | 56/110 | 23.5 |
| `rft-mix-c3b-s42` | Matplotlib | 61.0% | 47/77 | 32.7 |
| `rft-mix-c3b-s42` | Tensorflow | 63.6% | 14/22 | 23.4 |
| `rft-mix-c3b-s42` | Scipy | 32.1% | 17/53 | 43.6 |
| `rft-mix-c3b-s42` | Sklearn | 35.1% | 20/57 | 39.2 |
| `rft-mix-c3b-s42` | Pytorch | 35.3% | 12/34 | 22.6 |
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
| `sft-dsonlyx3-inline-c3b-s42` | Pandas | 29.0% | 42/145 | 37.3 |
| `sft-dsonlyx3-inline-c3b-s42` | Numpy | 38.2% | 42/110 | 26.9 |
| `sft-dsonlyx3-inline-c3b-s42` | Matplotlib | 52.0% | 40/77 | 28.4 |
| `sft-dsonlyx3-inline-c3b-s42` | Tensorflow | 50.0% | 11/22 | 26.5 |
| `sft-dsonlyx3-inline-c3b-s42` | Scipy | 34.0% | 18/53 | 41.5 |
| `sft-dsonlyx3-inline-c3b-s42` | Sklearn | 36.8% | 21/57 | 36.7 |
| `sft-dsonlyx3-inline-c3b-s42` | Pytorch | 35.3% | 12/34 | 18.2 |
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
| `Qwen2.5-3B-Instruct-3shot` | Pandas | 17.2% | 25/145 | 232.9 |
| `Qwen2.5-3B-Instruct-3shot` | Numpy | 40.9% | 45/110 | 120.1 |
| `Qwen2.5-3B-Instruct-3shot` | Matplotlib | 50.6% | 39/77 | 41.0 |
| `Qwen2.5-3B-Instruct-3shot` | Tensorflow | 31.8% | 7/22 | 78.7 |
| `Qwen2.5-3B-Instruct-3shot` | Scipy | 22.6% | 12/53 | 251.7 |
| `Qwen2.5-3B-Instruct-3shot` | Sklearn | 15.8% | 9/57 | 191.7 |
| `Qwen2.5-3B-Instruct-3shot` | Pytorch | 32.4% | 11/34 | 74.3 |
| `Qwen2.5-3B-Instruct` | Pandas | 22.1% | 32/145 | 63.2 |
| `Qwen2.5-3B-Instruct` | Numpy | 33.6% | 37/110 | 38.4 |
| `Qwen2.5-3B-Instruct` | Matplotlib | 50.6% | 39/77 | 38.3 |
| `Qwen2.5-3B-Instruct` | Tensorflow | 31.8% | 7/22 | 39.7 |
| `Qwen2.5-3B-Instruct` | Scipy | 24.5% | 13/53 | 69.0 |
| `Qwen2.5-3B-Instruct` | Sklearn | 15.8% | 9/57 | 57.1 |
| `Qwen2.5-3B-Instruct` | Pytorch | 26.5% | 9/34 | 37.9 |
| `Qwen2.5-3B-Instruct-3shot-bm25` | Pandas | 14.5% | 21/145 | 280.3 |
| `Qwen2.5-3B-Instruct-3shot-bm25` | Numpy | 24.6% | 27/110 | 165.4 |
| `Qwen2.5-3B-Instruct-3shot-bm25` | Matplotlib | 62.3% | 48/77 | 35.0 |
| `Qwen2.5-3B-Instruct-3shot-bm25` | Tensorflow | 31.8% | 7/22 | 105.1 |
| `Qwen2.5-3B-Instruct-3shot-bm25` | Scipy | 20.8% | 11/53 | 269.5 |
| `Qwen2.5-3B-Instruct-3shot-bm25` | Sklearn | 24.6% | 14/57 | 191.1 |
| `Qwen2.5-3B-Instruct-3shot-bm25` | Pytorch | 44.1% | 15/34 | 75.8 |

## Evaluation Methodology
- **Evaluation Split**: family-grouped folds of `xlangai/DS-1000` (`splits/ds1000_grouped_2fold.json`); no `(library, perturbation_origin_id)` family appears in both train and eval. DS-1000 is used for in-domain adaptation, not as an unseen benchmark.
- **Prompting**: ChatML `<|im_start|>user ... <|im_end|><|im_start|>assistant` with problem code context prefilled directly before `BEGIN SOLUTION`.
- **Precision**: Models are loaded in 16-bit (pass `--load_in_4bit` for 4-bit); the precision is recorded per run. Solutions are re-indented to fit the `[insert]` slot of DS-1000 `def f(...)` problems.
- **Accuracy mode**: batched greedy generation (left padding, no streamer). Raw model outputs are stored in the result JSON; `--rescore <json>` re-runs the tests on them after a harness change, without regenerating. Batched greedy can flip a few problems versus single-prompt generation through padding/batching numerics.
- **Latency mode**: fixed subset (seeded random sample of 50 problems from the eval fold, B by default), warmup, batch size 1, streamed generation; TTFT, decode tok/s and end-to-end latency (p50/p95) plus peak VRAM. No tests are run.
- **Execution Testing**: Code verified against original DS-1000 test cases with strict assertion checks, each problem in its own process and temp working dir (run in parallel, CPU cores - 1 workers), using a Python 3.10 interpreter pinned to the official DS-1000 library versions (pandas 1.5.3, numpy 1.26.4, ...; see `requirements-exec.txt`). Interpreter and library versions are recorded in each result JSON (`metadata.exec_env`).
- **Harness validation**: the unmodified DS-1000 reference solutions run through the same extract/fit/execute path as model outputs: **1000/1000 pass** (checked 2026-11-18; `scripts/check_references.py`), so the harness itself caps no model's score.

*Report generated automatically on 2026-11-26 19:15:24.*