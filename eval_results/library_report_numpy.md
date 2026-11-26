### Numpy (fold B), paired on identical problems

| run | n | pass@1 | 95% CI | wrapper rate | vs base (McNemar p, diff pp) | vs in-domain |
|---|---|---|---|---|---|---|
| base | 110 | 43.6% (48) | [34.7, 53.0] | 0.0% | - | - |
| in-domain | 110 | 50.0% (55) | [40.8, 59.2] | 0.0% | p=0.118, +6.4 [-0.9, +12.7] (11/4) | - |
| held-out | 110 | 50.0% (55) | [40.8, 59.2] | 0.0% | p=0.118, +6.4 [+0.0, +12.7] (11/4) | p=1.000, +0.0 [-4.5, +4.5] (3/3) |
| size-matched | 110 | 47.3% (52) | [38.2, 56.5] | 0.0% | p=0.454, +3.6 [-3.6, +10.9] (10/6) | p=0.453, -2.7 [-7.3, +1.8] (2/5) |

(a/b) = problems solved only by the row / only by the comparison run. The first `--arm` is the in-domain reference.
