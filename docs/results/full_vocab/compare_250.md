# Vocabulary comparison: transformer-hpl-v1 vs transformer-hpl-full-v1

Test-signer clips of the 250 signs of `transformer-hpl-v1` (asl_citizen/splits/test.csv; n=3184, 0 without landmarks). Top-k (%) with 95% bootstrap CIs; delta in percentage points vs `small` on the same clips (95% paired bootstrap). `full_restricted`: `transformer-hpl-full-v1` scored only over these 250 signs. `full_open`: its own 2731-way output.

| Scoring | Model | n | Top-1 | 95% CI | Top-5 | 95% CI | Delta top-1 | Delta top-5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| small | transformer-hpl-v1 | 3184 | 81.56 | 80.21-82.88 | 94.72 | 93.94-95.48 | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |
| full_restricted | transformer-hpl-full-v1 | 3184 | 83.10 | 81.82-84.39 | 93.56 | 92.68-94.35 | +1.54 (+0.25 to +2.83) | -1.16 (-2.04 to -0.22) |
| full_open | transformer-hpl-full-v1 | 3184 | 65.52 | 63.76-67.09 | 85.65 | 84.42-86.87 | -16.05 (-17.78 to -14.45) | -9.08 (-10.27 to -7.95) |
