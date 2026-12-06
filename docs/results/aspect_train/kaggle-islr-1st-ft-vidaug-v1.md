# Evaluation: kaggle-islr-1st-ft-vidaug-v1

Top-k accuracy (%) with 95% bootstrap CIs (1000 clip-level resamples). tau = 0.4071 selected on val (n=949) for precision >= 0.95: val precision 0.9508, coverage 0.9852.

Delta: percentage points vs `clean` on the clips both have (95% paired bootstrap).

| Condition | n | Hands | Top-1 | 95% CI | Top-5 | 95% CI | Coverage @tau | Acc. @tau | Delta top-1 | Delta top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 3184 | 43.26 | 90.23 | 89.16-91.17 | 98.46 | 97.99-98.90 | 97.90 | 91.75 | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |
| glasses_like | 3184 | 40.37 | 75.19 | 73.65-76.63 | 92.34 | 91.46-93.31 | 90.23 | 81.00 | -15.04 (-16.52 to -13.66) | -6.12 (-7.04 to -5.18) |
| glasses_like_portrait | 3184 | 40.49 | 82.51 | 81.28-83.83 | 95.54 | 94.85-96.23 | 94.25 | 86.00 | -7.73 (-9.01 to -6.47) | -2.92 (-3.67 to -2.26) |
| glasses_like_portrait_4x3 | 3184 | 40.49 | 82.51 | 81.28-83.83 | 95.54 | 94.85-96.23 | 94.25 | 86.00 | -7.73 (-9.01 to -6.47) | -2.92 (-3.67 to -2.26) |
