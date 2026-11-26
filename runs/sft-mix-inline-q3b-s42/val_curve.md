| Epoch | Val pass@1 | 95% CI | Solved | Avg tokens | Natural stop % |
|---|---|---|---|---|---|
| 0 | 23.2% | 16.4-31.8 | 26/112 | 59.0 | 99.1 |
| 1 | 30.4% | 22.6-39.4 | 34/112 | 37.5 | 100.0 |
| 2 | 32.1% | 24.2-41.3 | 36/112 | 35.1 | 100.0 |

| Epoch | Eval loss |
|---|---|
| 0.50 | 0.6433 |
| 0.99 | 0.6202 |
| 1.49 | 0.6261 |
| 1.99 | 0.6289 |
| 2.00 | 0.6281 |

Verdict: best epoch 2 (32.14%), last epoch 2 (32.14%), SE about 4.4pp; eval loss rises after its minimum (overfitting signal); differences within noise: keep the epoch count
