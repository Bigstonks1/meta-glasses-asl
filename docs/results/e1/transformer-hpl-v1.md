# Evaluation: transformer-hpl-v1

Top-k accuracy (%) with 95% bootstrap CIs (1000 clip-level resamples). tau = 0.1503 selected on val (n=949) for precision >= 0.90: val precision 0.9004, coverage 0.9631.

Delta: percentage points vs `clean` on the clips both have (95% paired bootstrap).

| Condition | n | Top-1 | 95% CI | Top-5 | 95% CI | Coverage @tau | Acc. @tau | Delta top-1 | Delta top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 3184 | 81.56 | 80.21-82.88 | 94.72 | 93.94-95.48 | 94.60 | 84.43 | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |
