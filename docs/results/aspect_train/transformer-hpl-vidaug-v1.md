# Evaluation: transformer-hpl-vidaug-v1

Top-k accuracy (%) with 95% bootstrap CIs (1000 clip-level resamples). tau = 0.6739 selected on val (n=949) for precision >= 0.95: val precision 0.9506, coverage 0.8967.

Delta: percentage points vs `clean` on the clips both have (95% paired bootstrap).

| Condition | n | Hands | Top-1 | 95% CI | Top-5 | 95% CI | Coverage @tau | Acc. @tau | Delta top-1 | Delta top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 3184 | 43.26 | 84.20 | 82.91-85.43 | 95.92 | 95.19-96.58 | 85.18 | 91.08 | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |
| glasses_like | 3184 | 40.37 | 72.14 | 70.67-73.71 | 89.98 | 88.94-91.02 | 71.67 | 86.42 | -12.06 (-13.44 to -10.74) | -5.94 (-6.88 to -5.06) |
| glasses_like_portrait | 3184 | 40.49 | 40.92 | 39.23-42.56 | 68.69 | 67.21-70.20 | 41.21 | 63.03 | -43.28 (-45.10 to -41.55) | -27.23 (-28.90 to -25.72) |
| glasses_like_portrait_4x3 | 3184 | 40.49 | 77.17 | 75.75-78.58 | 92.27 | 91.27-93.15 | 77.54 | 88.54 | -7.04 (-8.29 to -5.84) | -3.64 (-4.46 to -2.83) |
