### Sanitized (capability, primary)

| Model | Precision | HumanEval | HumanEval+ | MBPP | MBPP+ | Truncated |
|---|---|---|---|---|---|---|
| Instruct_Aligned | 16bit | 67.7% [60.2, 74.4] (111/164) | 64.0% [56.4, 71.0] (105/164) | 75.1% [70.5, 79.2] (284/378) | 64.0% [59.1, 68.7] (242/378) | humaneval 3, mbpp 9 |
| Qwen2.5-3B-Instruct | 16bit | 76.2% [69.2, 82.1] (125/164) | 71.3% [64.0, 77.7] (117/164) | 69.0% [64.2, 73.5] (261/378) | 60.3% [55.3, 65.1] (228/378) | humaneval 1, mbpp 0 |
| Qwen2.5-Coder-3B-Instruct | 16bit | 84.1% [77.8, 88.9] (138/164) | 81.1% [74.4, 86.4] (133/164) | 73.5% [68.9, 77.7] (278/378) | 62.2% [57.2, 66.9] (235/378) | humaneval 1, mbpp 0 |
| sft-mix-inline-c3b-s42 | 16bit | 79.3% [72.4, 84.8] (130/164) | 73.2% [65.9, 79.4] (120/164) | 71.7% [67.0, 76.0] (271/378) | 61.4% [56.4, 66.1] (232/378) | humaneval 0, mbpp 0 |
| sft-mix-inline-q3b-s42 | 16bit | 68.3% [60.8, 74.9] (112/164) | 62.8% [55.2, 69.8] (103/164) | 72.5% [67.8, 76.7] (274/378) | 61.6% [56.6, 66.4] (233/378) | humaneval 1, mbpp 2 |
| sft-mix-raw-q3b-s42 | 16bit | 67.7% [60.2, 74.4] (111/164) | 61.6% [54.0, 68.7] (101/164) | 72.0% [67.2, 76.2] (272/378) | 61.1% [56.1, 65.9] (231/378) | humaneval 1, mbpp 3 |

### Raw (behaviour as run)

| Model | Precision | HumanEval | HumanEval+ | MBPP | MBPP+ | Truncated |
|---|---|---|---|---|---|---|
| Instruct_Aligned | 16bit | 67.7% [60.2, 74.4] (111/164) | 64.0% [56.4, 71.0] (105/164) | 60.6% [55.6, 65.4] (229/378) | 53.4% [48.4, 58.4] (202/378) | humaneval 3, mbpp 9 |
| Qwen2.5-3B-Instruct | 16bit | 73.8% [66.6, 79.9] (121/164) | 68.9% [61.5, 75.5] (113/164) | 68.3% [63.4, 72.7] (258/378) | 59.8% [54.8, 64.6] (226/378) | humaneval 1, mbpp 0 |
| Qwen2.5-Coder-3B-Instruct | 16bit | 78.0% [71.1, 83.7] (128/164) | 75.0% [67.9, 81.0] (123/164) | 73.5% [68.9, 77.7] (278/378) | 62.2% [57.2, 66.9] (235/378) | humaneval 1, mbpp 0 |
| sft-mix-inline-c3b-s42 | 16bit | 79.3% [72.4, 84.8] (130/164) | 73.2% [65.9, 79.4] (120/164) | 70.9% [66.1, 75.3] (268/378) | 60.6% [55.6, 65.4] (229/378) | humaneval 0, mbpp 0 |
| sft-mix-inline-q3b-s42 | 16bit | 67.1% [59.6, 73.8] (110/164) | 62.2% [54.6, 69.3] (102/164) | 66.9% [62.0, 71.5] (253/378) | 57.4% [52.4, 62.3] (217/378) | humaneval 1, mbpp 2 |
| sft-mix-raw-q3b-s42 | 16bit | 65.9% [58.3, 72.7] (108/164) | 60.4% [52.7, 67.5] (99/164) | 64.6% [59.6, 69.2] (244/378) | 55.8% [50.8, 60.7] (211/378) | humaneval 1, mbpp 3 |

### Paired vs base, sanitized (strict '+' criterion, exact McNemar; FLAG = pooled drop with p < 0.05)

| Comparison | Set | n | only run | only base | diff | p |
|---|---|---|---|---|---|---|
| Instruct_Aligned vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 7 | 35 | -17.1 pp | 0.000 |
| Instruct_Aligned vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 33 | 26 | +1.9 pp | 0.435 |
| Instruct_Aligned vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 40 | 61 | -3.9 pp | 0.046 **FLAG** |
| Qwen2.5-3B-Instruct vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 8 | 24 | -9.8 pp | 0.007 |
| Qwen2.5-3B-Instruct vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 39 | 46 | -1.9 pp | 0.515 |
| Qwen2.5-3B-Instruct vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 47 | 70 | -4.2 pp | 0.042 **FLAG** |
| sft-mix-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 4 | 17 | -7.9 pp | 0.007 |
| sft-mix-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 17 | 20 | -0.8 pp | 0.743 |
| sft-mix-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 21 | 37 | -3.0 pp | 0.048 **FLAG** |
| sft-mix-inline-q3b-s42 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 6 | 36 | -18.3 pp | 0.000 |
| sft-mix-inline-q3b-s42 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 32 | 34 | -0.5 pp | 0.902 |
| sft-mix-inline-q3b-s42 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 38 | 70 | -5.9 pp | 0.003 **FLAG** |
| sft-mix-raw-q3b-s42 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 4 | 36 | -19.5 pp | 0.000 |
| sft-mix-raw-q3b-s42 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 32 | 36 | -1.1 pp | 0.716 |
| sft-mix-raw-q3b-s42 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 36 | 72 | -6.6 pp | 0.001 **FLAG** |

### Paired vs base, raw (strict '+' criterion, exact McNemar; FLAG = pooled drop with p < 0.05)

| Comparison | Set | n | only run | only base | diff | p |
|---|---|---|---|---|---|---|
| Instruct_Aligned vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 13 | 31 | -11.0 pp | 0.010 |
| Instruct_Aligned vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 26 | 59 | -8.7 pp | 0.000 |
| Instruct_Aligned vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 39 | 90 | -9.4 pp | 0.000 **FLAG** |
| Qwen2.5-3B-Instruct vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 14 | 24 | -6.1 pp | 0.143 |
| Qwen2.5-3B-Instruct vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 38 | 47 | -2.4 pp | 0.386 |
| Qwen2.5-3B-Instruct vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 52 | 71 | -3.5 pp | 0.104 |
| sft-mix-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 13 | 16 | -1.8 pp | 0.711 |
| sft-mix-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 17 | 23 | -1.6 pp | 0.430 |
| sft-mix-inline-c3b-s42 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 30 | 39 | -1.7 pp | 0.336 |
| sft-mix-inline-q3b-s42 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 13 | 34 | -12.8 pp | 0.003 |
| sft-mix-inline-q3b-s42 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 28 | 46 | -4.8 pp | 0.047 |
| sft-mix-inline-q3b-s42 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 41 | 80 | -7.2 pp | 0.000 **FLAG** |
| sft-mix-raw-q3b-s42 vs Qwen2.5-Coder-3B-Instruct | HumanEval+ | 164 | 9 | 33 | -14.6 pp | 0.000 |
| sft-mix-raw-q3b-s42 vs Qwen2.5-Coder-3B-Instruct | MBPP+ | 378 | 29 | 53 | -6.3 pp | 0.011 |
| sft-mix-raw-q3b-s42 vs Qwen2.5-Coder-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 38 | 86 | -8.9 pp | 0.000 **FLAG** |

Greedy pass@1, 95% Wilson CIs. Harness: general-2026-11-19
