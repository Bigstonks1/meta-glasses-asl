# i3d-ft-vidaug-v1 vs transformer-hpl-vidaug-v1

Init: ASL Citizen released weights. Epochs: 12. Batching: batch 6; eval batch 6. tau = 0.8045 (val precision 0.9510, coverage 0.8166; selected on clean val for precision >= 0.95). Comparison-only model, never served.

Top-k accuracy (%) on the test clips both models were evaluated on, 95% bootstrap CIs (1000 clip-level resamples). Ext - ours: percentage points, 95% paired bootstrap.

| Condition | n | Ext top-1 | Ours top-1 | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 3184 | 84.67 (83.42-85.93) | 84.20 (82.95-85.49) | +0.47 (-1.07 to +1.98) | 97.05 (96.48-97.64) | 95.92 (95.29-96.64) | +1.13 (+0.31 to +1.88) |
| glasses_like | 3184 | 51.07 (49.47-52.89) | 72.14 (70.67-73.68) | -21.07 (-23.18 to -18.81) | 77.83 (76.29-79.21) | 89.98 (88.91-91.02) | -12.15 (-13.85 to -10.49) |

Recomputed top-1 on all of the run's clips vs its eval/<id>/results.csv:

- clean: 84.67 recomputed, 84.67 recorded (match)
- glasses_like: 51.07 recomputed, 51.07 recorded (match)
