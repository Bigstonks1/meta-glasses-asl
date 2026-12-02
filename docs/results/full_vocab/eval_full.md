# Evaluation: transformer-hpl-full-v1

Top-k accuracy (%) with 95% bootstrap CIs (1000 clip-level resamples). tau = 0.9816 selected on val (n=10304) for precision >= 0.95: val precision 0.9500, coverage 0.3515.

Delta: percentage points vs `clean` on the clips both have (95% paired bootstrap).

| Condition | n | Top-1 | 95% CI | Top-5 | 95% CI | Coverage @tau | Acc. @tau | Delta top-1 | Delta top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 32941 | 63.80 | 63.28-64.33 | 84.11 | 83.69-84.51 | 25.08 | 93.40 | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |
