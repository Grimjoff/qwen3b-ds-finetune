| Epoch | Val pass@1 | 95% CI | Solved | Avg tokens | Natural stop % |
|---|---|---|---|---|---|
| 0 | 22.3% | 15.6-30.9 | 25/112 | 55.0 | 98.2 |
| 1 | 24.1% | 17.1-32.8 | 27/112 | 35.6 | 100.0 |
| 2 | 25.0% | 17.9-33.8 | 28/112 | 40.8 | 100.0 |

| Epoch | Eval loss |
|---|---|
| 0.50 | 0.6196 |
| 1.00 | 0.7932 |
| 1.50 | 1.0081 |
| 2.00 | 1.0482 |

Verdict: best epoch 2 (25.0%), last epoch 2 (25.0%), SE about 4.1pp; eval loss rises after its minimum (overfitting signal); differences within noise: keep the epoch count
