# Evaluation: transformer-hpl-vidaug-aspect-v1

Top-k accuracy (%) with 95% bootstrap CIs (1000 clip-level resamples). tau = 0.7695 selected on val (n=949) for precision >= 0.95: val precision 0.9500, coverage 0.8008.

Delta: percentage points vs `clean` on the clips both have (95% paired bootstrap).

| Condition | n | Hands | Top-1 | 95% CI | Top-5 | 95% CI | Coverage @tau | Acc. @tau | Delta top-1 | Delta top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 3184 | 43.26 | 80.21 | 78.71-81.56 | 95.13 | 94.35-95.85 | 71.64 | 93.12 | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |
| glasses_like | 3184 | 40.37 | 65.36 | 63.79-66.90 | 86.53 | 85.30-87.72 | 56.22 | 87.65 | -14.86 (-16.36 to -13.32) | -8.61 (-9.77 to -7.44) |
| glasses_like_portrait | 3184 | 40.49 | 57.66 | 56.06-59.30 | 84.52 | 83.29-85.77 | 44.41 | 82.11 | -22.55 (-24.22 to -20.89) | -10.62 (-11.84 to -9.42) |
| glasses_like_portrait_4x3 | 3184 | 40.49 | 71.33 | 69.82-72.90 | 90.20 | 89.16-91.21 | 60.58 | 90.31 | -8.89 (-10.46 to -7.47) | -4.93 (-5.84 to -3.93) |
