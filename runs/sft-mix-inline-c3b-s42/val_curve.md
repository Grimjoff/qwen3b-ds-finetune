| Epoch | Val pass@1 | 95% CI | Solved | Avg tokens | Natural stop % |
|---|---|---|---|---|---|
| 0 | 22.3% | 15.6-30.9 | 25/112 | 55.0 | 98.2 |
| 1 | 25.9% | 18.7-34.7 | 29/112 | 30.5 | 100.0 |
| 2 | 27.7% | 20.2-36.6 | 31/112 | 33.7 | 99.1 |

| Epoch | Eval loss |
|---|---|
| 0.50 | 0.6407 |
| 0.99 | 0.6107 |
| 1.49 | 0.6062 |
| 1.99 | 0.6077 |
| 2.00 | 0.6090 |

Verdict: best epoch 2 (27.68%), last epoch 2 (27.68%), SE about 4.2pp; eval loss rises after its minimum (overfitting signal); differences within noise: keep the epoch count
