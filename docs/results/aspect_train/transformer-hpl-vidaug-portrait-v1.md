# Evaluation: transformer-hpl-vidaug-portrait-v1

Top-k accuracy (%) with 95% bootstrap CIs (1000 clip-level resamples). tau = 0.6998 selected on val (n=949) for precision >= 0.95: val precision 0.9503, coverage 0.9115.

Delta: percentage points vs `clean` on the clips both have (95% paired bootstrap).

| Condition | n | Hands | Top-1 | 95% CI | Top-5 | 95% CI | Coverage @tau | Acc. @tau | Delta top-1 | Delta top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 3184 | 43.26 | 84.36 | 83.07-85.68 | 96.11 | 95.38-96.80 | 84.67 | 91.91 | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |
| glasses_like | 3184 | 40.37 | 71.98 | 70.45-73.71 | 88.76 | 87.63-89.92 | 70.79 | 86.73 | -12.37 (-13.79 to -11.02) | -7.35 (-8.42 to -6.28) |
| glasses_like_portrait | 3184 | 40.49 | 44.13 | 42.40-45.89 | 70.67 | 69.19-72.08 | 42.71 | 66.84 | -40.23 (-41.99 to -38.44) | -25.44 (-26.98 to -23.90) |
| glasses_like_portrait_4x3 | 3184 | 40.49 | 77.07 | 75.63-78.52 | 93.12 | 92.18-94.00 | 76.26 | 88.63 | -7.29 (-8.57 to -6.03) | -2.98 (-3.80 to -2.20) |
