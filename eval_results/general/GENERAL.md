### Sanitized (capability, primary)

| Model | Precision | HumanEval | HumanEval+ | MBPP | MBPP+ | Truncated |
|---|---|---|---|---|---|---|
| Instruct_Aligned | 16bit | 67.7% [60.2, 74.4] (111/164) | 64.0% [56.4, 71.0] (105/164) | 75.1% [70.5, 79.2] (284/378) | 64.0% [59.1, 68.7] (242/378) | humaneval 3, mbpp 9 |
| Qwen2.5-3B-Instruct | 16bit | 76.2% [69.2, 82.1] (125/164) | 71.3% [64.0, 77.7] (117/164) | 69.0% [64.2, 73.5] (261/378) | 60.3% [55.3, 65.1] (228/378) | humaneval 1, mbpp 0 |
| Qwen2.5-Coder-3B-Instruct | 16bit | 84.1% [77.8, 88.9] (138/164) | 81.1% [74.4, 86.4] (133/164) | 73.5% [68.9, 77.7] (278/378) | 62.2% [57.2, 66.9] (235/378) | humaneval 1, mbpp 0 |
| rft-mix-c3b-s42 | 16bit | 84.1% [77.8, 88.9] (138/164) | 78.0% [71.1, 83.7] (128/164) | 73.3% [68.6, 77.5] (277/378) | 61.1% [56.1, 65.9] (231/378) | humaneval 6, mbpp 1 |
| sft-ds-inline-c3b-s42 | 16bit | 78.0% [71.1, 83.7] (128/164) | 73.8% [66.6, 79.9] (121/164) | 72.0% [67.2, 76.2] (272/378) | 61.6% [56.6, 66.4] (233/378) | humaneval 14, mbpp 0 |
| sft-dsonlyx3-inline-c3b-s42 | 16bit | 74.4% [67.2, 80.5] (122/164) | 70.1% [62.7, 76.6] (115/164) | 73.5% [68.9, 77.7] (278/378) | 62.4% [57.4, 67.2] (236/378) | humaneval 8, mbpp 0 |
| sft-mix-inline-c3b-s1 | 16bit | 80.5% [73.8, 85.8] (132/164) | 73.2% [65.9, 79.4] (120/164) | 72.5% [67.8, 76.7] (274/378) | 61.9% [56.9, 66.7] (234/378) | humaneval 1, mbpp 1 |
| sft-mix-inline-c3b-s2 | 16bit | 78.7% [71.8, 84.2] (129/164) | 73.2% [65.9, 79.4] (120/164) | 71.7% [67.0, 76.0] (271/378) | 61.4% [56.4, 66.1] (232/378) | humaneval 0, mbpp 1 |
| sft-mix-inline-c3b-s42 | 16bit | 79.3% [72.4, 84.8] (130/164) | 73.2% [65.9, 79.4] (120/164) | 71.7% [67.0, 76.0] (271/378) | 61.4% [56.4, 66.1] (232/378) | humaneval 0, mbpp 0 |
| sft-mix-inline-q3b-s42 | 16bit | 68.3% [60.8, 74.9] (112/164) | 62.8% [55.2, 69.8] (103/164) | 72.5% [67.8, 76.7] (274/378) | 61.6% [56.6, 66.4] (233/378) | humaneval 1, mbpp 2 |
| sft-mix-nonumpy-inline-c3b-s42 | 16bit | 78.0% [71.1, 83.7] (128/164) | 73.2% [65.9, 79.4] (120/164) | 72.0% [67.2, 76.2] (272/378) | 61.4% [56.4, 66.1] (232/378) | humaneval 0, mbpp 0 |
| sft-mix-raw-q3b-s42 | 16bit | 67.7% [60.2, 74.4] (111/164) | 61.6% [54.0, 68.7] (101/164) | 72.0% [67.2, 76.2] (272/378) | 61.1% [56.1, 65.9] (231/378) | humaneval 1, mbpp 3 |
| sft-mix-sizematched-inline-c3b-s42 | 16bit | 79.9% [73.1, 85.3] (131/164) | 73.8% [66.6, 79.9] (121/164) | 72.0% [67.2, 76.2] (272/378) | 61.4% [56.4, 66.1] (232/378) | humaneval 1, mbpp 1 |

### Raw (behaviour as run)

| Model | Precision | HumanEval | HumanEval+ | MBPP | MBPP+ | Truncated |
|---|---|---|---|---|---|---|
| Instruct_Aligned | 16bit | 67.7% [60.2, 74.4] (111/164) | 64.0% [56.4, 71.0] (105/164) | 60.6% [55.6, 65.4] (229/378) | 53.4% [48.4, 58.4] (202/378) | humaneval 3, mbpp 9 |
| Qwen2.5-3B-Instruct | 16bit | 73.8% [66.6, 79.9] (121/164) | 68.9% [61.5, 75.5] (113/164) | 68.3% [63.4, 72.7] (258/378) | 59.8% [54.8, 64.6] (226/378) | humaneval 1, mbpp 0 |
| Qwen2.5-Coder-3B-Instruct | 16bit | 78.0% [71.1, 83.7] (128/164) | 75.0% [67.9, 81.0] (123/164) | 73.5% [68.9, 77.7] (278/378) | 62.2% [57.2, 66.9] (235/378) | humaneval 1, mbpp 0 |
| rft-mix-c3b-s42 | 16bit | 77.4% [70.5, 83.2] (127/164) | 71.3% [64.0, 77.7] (117/164) | 73.0% [68.3, 77.2] (276/378) | 60.8% [55.8, 65.6] (230/378) | humaneval 6, mbpp 1 |
| sft-ds-inline-c3b-s42 | 16bit | 70.1% [62.7, 76.6] (115/164) | 65.9% [58.3, 72.7] (108/164) | 71.7% [67.0, 76.0] (271/378) | 61.4% [56.4, 66.1] (232/378) | humaneval 14, mbpp 0 |
| sft-dsonlyx3-inline-c3b-s42 | 16bit | 68.9% [61.5, 75.5] (113/164) | 64.6% [57.1, 71.5] (106/164) | 73.0% [68.3, 77.2] (276/378) | 61.9% [56.9, 66.7] (234/378) | humaneval 8, mbpp 0 |
| sft-mix-inline-c3b-s1 | 16bit | 80.5% [73.8, 85.8] (132/164) | 73.2% [65.9, 79.4] (120/164) | 71.7% [67.0, 76.0] (271/378) | 61.1% [56.1, 65.9] (231/378) | humaneval 1, mbpp 1 |
| sft-mix-inline-c3b-s2 | 16bit | 78.7% [71.8, 84.2] (129/164) | 73.2% [65.9, 79.4] (120/164) | 71.2% [66.4, 75.5] (269/378) | 60.8% [55.8, 65.6] (230/378) | humaneval 0, mbpp 1 |
| sft-mix-inline-c3b-s42 | 16bit | 79.3% [72.4, 84.8] (130/164) | 73.2% [65.9, 79.4] (120/164) | 70.9% [66.1, 75.3] (268/378) | 60.6% [55.6, 65.4] (229/378) | humaneval 0, mbpp 0 |
| sft-mix-inline-q3b-s42 | 16bit | 67.1% [59.6, 73.8] (110/164) | 62.2% [54.6, 69.3] (102/164) | 66.9% [62.0, 71.5] (253/378) | 57.4% [52.4, 62.3] (217/378) | humaneval 1, mbpp 2 |
| sft-mix-nonumpy-inline-c3b-s42 | 16bit | 78.0% [71.1, 83.7] (128/164) | 73.2% [65.9, 79.4] (120/164) | 71.4% [66.7, 75.7] (270/378) | 60.8% [55.8, 65.6] (230/378) | humaneval 0, mbpp 0 |
| sft-mix-raw-q3b-s42 | 16bit | 65.9% [58.3, 72.7] (108/164) | 60.4% [52.7, 67.5] (99/164) | 64.6% [59.6, 69.2] (244/378) | 55.8% [50.8, 60.7] (211/378) | humaneval 1, mbpp 3 |
| sft-mix-sizematched-inline-c3b-s42 | 16bit | 79.9% [73.1, 85.3] (131/164) | 73.8% [66.6, 79.9] (121/164) | 71.2% [66.4, 75.5] (269/378) | 60.6% [55.6, 65.4] (229/378) | humaneval 1, mbpp 1 |

### Paired vs own base, sanitized (strict '+' criterion, exact McNemar; FLAG = pooled drop with p < 0.05)

| Comparison | Set | n | only run | only base | diff | p |
|---|---|---|---|---|---|---|
| Instruct_Aligned vs Qwen2.5-3B-Instruct | HumanEval+ | 164 | 12 | 24 | -7.3 pp | 0.065 |
| Instruct_Aligned vs Qwen2.5-3B-Instruct | MBPP+ | 378 | 41 | 27 | +3.7 pp | 0.114 |
| Instruct_Aligned vs Qwen2.5-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 53 | 51 | +0.4 pp | 0.922 |
| Qwen2.5-Coder-3B-Instruct vs Qwen2.5-3B-Instruct | HumanEval+ | 164 | 24 | 8 | +9.8 pp | 0.007 |
| Qwen2.5-Coder-3B-Instruct vs Qwen2.5-3B-Instruct | MBPP+ | 378 | 46 | 39 | +1.9 pp | 0.515 |
| Qwen2.5-Coder-3B-Instruct vs Qwen2.5-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 70 | 47 | +4.2 pp | 0.042 |
| rft-mix-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 5 | 10 | -3.0 pp | 0.302 |
| rft-mix-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 12 | 16 | -1.1 pp | 0.572 |
| rft-mix-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 17 | 26 | -1.7 pp | 0.222 |
| sft-ds-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 6 | 18 | -7.3 pp | 0.023 |
| sft-ds-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 15 | 17 | -0.5 pp | 0.860 |
| sft-ds-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 21 | 35 | -2.6 pp | 0.081 |
| sft-dsonlyx3-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 8 | 26 | -11.0 pp | 0.003 |
| sft-dsonlyx3-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 27 | 26 | +0.3 pp | 1.000 |
| sft-dsonlyx3-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 35 | 52 | -3.1 pp | 0.086 |
| sft-mix-inline-c3b-s1 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 4 | 17 | -7.9 pp | 0.007 |
| sft-mix-inline-c3b-s1 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 21 | 22 | -0.3 pp | 1.000 |
| sft-mix-inline-c3b-s1 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 25 | 39 | -2.6 pp | 0.103 |
| sft-mix-inline-c3b-s2 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 3 | 16 | -7.9 pp | 0.004 |
| sft-mix-inline-c3b-s2 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 17 | 20 | -0.8 pp | 0.743 |
| sft-mix-inline-c3b-s2 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 20 | 36 | -3.0 pp | 0.044 **FLAG** |
| sft-mix-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 4 | 17 | -7.9 pp | 0.007 |
| sft-mix-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 17 | 20 | -0.8 pp | 0.743 |
| sft-mix-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 21 | 37 | -3.0 pp | 0.048 **FLAG** |
| sft-mix-inline-q3b-s42 vs Qwen2.5-3B-Instruct | HumanEval+ | 164 | 11 | 25 | -8.5 pp | 0.029 |
| sft-mix-inline-q3b-s42 vs Qwen2.5-3B-Instruct | MBPP+ | 378 | 35 | 30 | +1.3 pp | 0.620 |
| sft-mix-inline-q3b-s42 vs Qwen2.5-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 46 | 55 | -1.7 pp | 0.426 |
| sft-mix-nonumpy-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 3 | 16 | -7.9 pp | 0.004 |
| sft-mix-nonumpy-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 17 | 20 | -0.8 pp | 0.743 |
| sft-mix-nonumpy-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 20 | 36 | -3.0 pp | 0.044 **FLAG** |
| sft-mix-raw-q3b-s42 vs Qwen2.5-3B-Instruct | HumanEval+ | 164 | 9 | 25 | -9.8 pp | 0.009 |
| sft-mix-raw-q3b-s42 vs Qwen2.5-3B-Instruct | MBPP+ | 378 | 37 | 34 | +0.8 pp | 0.813 |
| sft-mix-raw-q3b-s42 vs Qwen2.5-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 46 | 59 | -2.4 pp | 0.241 |
| sft-mix-sizematched-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 4 | 16 | -7.3 pp | 0.012 |
| sft-mix-sizematched-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 16 | 19 | -0.8 pp | 0.736 |
| sft-mix-sizematched-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 20 | 35 | -2.8 pp | 0.058 |

### Paired vs own base, raw (strict '+' criterion, exact McNemar; FLAG = pooled drop with p < 0.05)

| Comparison | Set | n | only run | only base | diff | p |
|---|---|---|---|---|---|---|
| Instruct_Aligned vs Qwen2.5-3B-Instruct | HumanEval+ | 164 | 15 | 23 | -4.9 pp | 0.256 |
| Instruct_Aligned vs Qwen2.5-3B-Instruct | MBPP+ | 378 | 32 | 56 | -6.3 pp | 0.014 |
| Instruct_Aligned vs Qwen2.5-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 47 | 79 | -5.9 pp | 0.006 **FLAG** |
| Qwen2.5-Coder-3B-Instruct vs Qwen2.5-3B-Instruct | HumanEval+ | 164 | 24 | 14 | +6.1 pp | 0.143 |
| Qwen2.5-Coder-3B-Instruct vs Qwen2.5-3B-Instruct | MBPP+ | 378 | 47 | 38 | +2.4 pp | 0.386 |
| Qwen2.5-Coder-3B-Instruct vs Qwen2.5-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 71 | 52 | +3.5 pp | 0.104 |
| rft-mix-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 10 | 16 | -3.7 pp | 0.327 |
| rft-mix-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 13 | 18 | -1.3 pp | 0.473 |
| rft-mix-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 23 | 34 | -2.0 pp | 0.185 |
| sft-ds-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 12 | 27 | -9.1 pp | 0.024 |
| sft-ds-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 16 | 19 | -0.8 pp | 0.736 |
| sft-ds-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 28 | 46 | -3.3 pp | 0.047 **FLAG** |
| sft-dsonlyx3-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 14 | 31 | -10.4 pp | 0.016 |
| sft-dsonlyx3-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 27 | 28 | -0.3 pp | 1.000 |
| sft-dsonlyx3-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 41 | 59 | -3.3 pp | 0.089 |
| sft-mix-inline-c3b-s1 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 13 | 16 | -1.8 pp | 0.711 |
| sft-mix-inline-c3b-s1 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 20 | 24 | -1.1 pp | 0.652 |
| sft-mix-inline-c3b-s1 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 33 | 40 | -1.3 pp | 0.483 |
| sft-mix-inline-c3b-s2 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 12 | 15 | -1.8 pp | 0.701 |
| sft-mix-inline-c3b-s2 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 17 | 22 | -1.3 pp | 0.522 |
| sft-mix-inline-c3b-s2 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 29 | 37 | -1.5 pp | 0.389 |
| sft-mix-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 13 | 16 | -1.8 pp | 0.711 |
| sft-mix-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 17 | 23 | -1.6 pp | 0.430 |
| sft-mix-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 30 | 39 | -1.7 pp | 0.336 |
| sft-mix-inline-q3b-s42 vs Qwen2.5-3B-Instruct | HumanEval+ | 164 | 14 | 25 | -6.7 pp | 0.108 |
| sft-mix-inline-q3b-s42 vs Qwen2.5-3B-Instruct | MBPP+ | 378 | 31 | 40 | -2.4 pp | 0.342 |
| sft-mix-inline-q3b-s42 vs Qwen2.5-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 45 | 65 | -3.7 pp | 0.070 |
| sft-mix-nonumpy-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 12 | 15 | -1.8 pp | 0.701 |
| sft-mix-nonumpy-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 18 | 23 | -1.3 pp | 0.533 |
| sft-mix-nonumpy-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 30 | 38 | -1.5 pp | 0.396 |
| sft-mix-raw-q3b-s42 vs Qwen2.5-3B-Instruct | HumanEval+ | 164 | 10 | 24 | -8.5 pp | 0.024 |
| sft-mix-raw-q3b-s42 vs Qwen2.5-3B-Instruct | MBPP+ | 378 | 32 | 47 | -4.0 pp | 0.115 |
| sft-mix-raw-q3b-s42 vs Qwen2.5-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 42 | 71 | -5.4 pp | 0.008 **FLAG** |
| sft-mix-sizematched-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 13 | 15 | -1.2 pp | 0.851 |
| sft-mix-sizematched-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 16 | 22 | -1.6 pp | 0.418 |
| sft-mix-sizematched-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 29 | 37 | -1.5 pp | 0.389 |

Greedy pass@1, 95% Wilson CIs. Harness: general-2026-11-19
