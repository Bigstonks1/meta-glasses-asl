# asl-citizen-stgcn-ft-vidaug-v1 vs transformer-hpl-vidaug-v1

Init: ASL Citizen released weights. Epochs: 100. Batching: batch 64. tau = 0.6158 (val precision 0.9506, coverage 0.8967; selected on clean val for precision >= 0.95). Comparison-only model, never served.

Top-k accuracy (%) on the test clips both models were evaluated on, 95% bootstrap CIs (1000 clip-level resamples). Ext - ours: percentage points, 95% paired bootstrap.

| Condition | n | Ext top-1 | Ours top-1 | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 3184 | 85.74 (84.64-86.93) | 84.20 (82.95-85.49) | +1.54 (+0.22 to +2.89) | 96.20 (95.54-96.89) | 95.92 (95.29-96.64) | +0.28 (-0.53 to +1.01) |
| glasses_like | 3184 | 64.60 (62.84-66.18) | 72.14 (70.67-73.68) | -7.54 (-9.23 to -5.90) | 83.89 (82.69-85.21) | 89.98 (88.91-91.02) | -6.09 (-7.32 to -4.81) |

Recomputed top-1 on all of the run's clips vs its eval/<id>/results.csv:

- clean: 85.74 recomputed, 85.74 recorded (match)
- glasses_like: 64.60 recomputed, 64.60 recorded (match)
