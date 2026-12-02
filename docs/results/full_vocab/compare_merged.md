# Vocabulary comparison: transformer-hpl-full-merged-v1 vs transformer-hpl-full-v1

Test-signer clips of the 2300 signs of `transformer-hpl-full-merged-v1` (asl_citizen/splits/test.csv; n=32941, 0 without landmarks). Top-k (%) with 95% bootstrap CIs; delta in percentage points vs `small` on the same clips (95% paired bootstrap). `full_restricted`: `transformer-hpl-full-v1` scored only over these 2300 signs. `full_open`: its own 2731-way output.

| Scoring | Model | n | Top-1 | 95% CI | Top-5 | 95% CI | Delta top-1 | Delta top-5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| small | transformer-hpl-full-merged-v1 | 32941 | 66.26 | 65.76-66.75 | 85.42 | 85.02-85.80 | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |
| full_restricted | transformer-hpl-full-v1 | 32941 | 65.68 | 65.19-66.21 | 85.49 | 85.10-85.89 | -0.58 (-1.02 to -0.13) | +0.07 (-0.25 to +0.40) |
| full_open | transformer-hpl-full-v1 | 32941 | 65.67 | 65.16-66.20 | 85.35 | 84.97-85.74 | -0.59 (-1.04 to -0.15) | -0.07 (-0.40 to +0.26) |
