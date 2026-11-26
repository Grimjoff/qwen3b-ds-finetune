| Epoch | Val pass@1 | 95% CI | Solved | Avg tokens | Natural stop % |
|---|---|---|---|---|---|
| 0 | 22.3% | 15.6-30.9 | 25/112 | 55.0 | 98.2 |
| 1 | 28.6% | 21.0-37.5 | 32/112 | 32.9 | 100.0 |
| 2 | 26.8% | 19.5-35.7 | 30/112 | 31.2 | 100.0 |

| Epoch | Eval loss |
|---|---|
| 0.50 | 0.7149 |
| 0.99 | 0.7842 |
| 1.49 | 0.8034 |
| 1.99 | 0.8035 |
| 2.00 | 0.8040 |

Verdict: best epoch 1 (28.57%), last epoch 2 (26.79%), SE about 4.2pp; eval loss rises after its minimum (overfitting signal); differences within noise: keep the epoch count
