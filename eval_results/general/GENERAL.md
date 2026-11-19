### Sanitized (capability, primary)

| Model | Precision | HumanEval | HumanEval+ | MBPP | MBPP+ | Truncated |
|---|---|---|---|---|---|---|
| Instruct_Aligned | 16bit | 67.7% [60.2, 74.4] (111/164) | 64.0% [56.4, 71.0] (105/164) | 75.1% [70.5, 79.2] (284/378) | 64.0% [59.1, 68.7] (242/378) | humaneval 3, mbpp 9 |
| Qwen2.5-3B-Instruct | 16bit | 76.2% [69.2, 82.1] (125/164) | 71.3% [64.0, 77.7] (117/164) | 69.0% [64.2, 73.5] (261/378) | 60.3% [55.3, 65.1] (228/378) | humaneval 1, mbpp 0 |

### Raw (behaviour as run)

| Model | Precision | HumanEval | HumanEval+ | MBPP | MBPP+ | Truncated |
|---|---|---|---|---|---|---|
| Instruct_Aligned | 16bit | 67.7% [60.2, 74.4] (111/164) | 64.0% [56.4, 71.0] (105/164) | 60.6% [55.6, 65.4] (229/378) | 53.4% [48.4, 58.4] (202/378) | humaneval 3, mbpp 9 |
| Qwen2.5-3B-Instruct | 16bit | 73.8% [66.6, 79.9] (121/164) | 68.9% [61.5, 75.5] (113/164) | 68.3% [63.4, 72.7] (258/378) | 59.8% [54.8, 64.6] (226/378) | humaneval 1, mbpp 0 |

### Paired vs base, sanitized (strict '+' criterion, exact McNemar; FLAG = pooled drop with p < 0.05)

| Comparison | Set | n | only run | only base | diff | p |
|---|---|---|---|---|---|---|
| Instruct_Aligned vs Qwen2.5-3B-Instruct | HumanEval+ | 164 | 12 | 24 | -7.3 pp | 0.065 |
| Instruct_Aligned vs Qwen2.5-3B-Instruct | MBPP+ | 378 | 41 | 27 | +3.7 pp | 0.114 |
| Instruct_Aligned vs Qwen2.5-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 53 | 51 | +0.4 pp | 0.922 |

### Paired vs base, raw (strict '+' criterion, exact McNemar; FLAG = pooled drop with p < 0.05)

| Comparison | Set | n | only run | only base | diff | p |
|---|---|---|---|---|---|---|
| Instruct_Aligned vs Qwen2.5-3B-Instruct | HumanEval+ | 164 | 15 | 23 | -4.9 pp | 0.256 |
| Instruct_Aligned vs Qwen2.5-3B-Instruct | MBPP+ | 378 | 32 | 56 | -6.3 pp | 0.014 |
| Instruct_Aligned vs Qwen2.5-3B-Instruct | pooled (HE+ + MBPP+) | 542 | 47 | 79 | -5.9 pp | 0.006 **FLAG** |

Greedy pass@1, 95% Wilson CIs. Harness: general-2026-11-19
