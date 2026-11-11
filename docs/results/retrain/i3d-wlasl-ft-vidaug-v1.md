# i3d-wlasl-ft-vidaug-v1 [WLASL-initialized] vs transformer-hpl-vidaug-v1

Init: WLASL weights. Epochs: 12. Batching: batch 6; eval batch 6. tau = 0.7891 (val precision 0.9510, coverage 0.7956; selected on clean val for precision >= 0.95). Comparison-only model, never served.

Top-k accuracy (%) on the test clips both models were evaluated on, 95% bootstrap CIs (1000 clip-level resamples). Ext - ours: percentage points, 95% paired bootstrap.

| Condition | n | Ext top-1 | Ours top-1 | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 3184 | 81.53 (80.21-82.85) | 84.20 (82.95-85.49) | -2.67 (-4.27 to -1.13) | 96.11 (95.41-96.77) | 95.92 (95.29-96.64) | +0.19 (-0.66 to +0.97) |
| glasses_like | 3184 | 53.64 (51.88-55.43) | 72.14 (70.67-73.68) | -18.50 (-20.60 to -16.55) | 80.21 (78.83-81.53) | 89.98 (88.91-91.02) | -9.77 (-11.31 to -8.20) |

Recomputed top-1 on all of the run's clips vs its eval/<id>/results.csv:

- clean: 81.53 recomputed, 81.53 recorded (match)
- glasses_like: 53.64 recomputed, 53.64 recorded (match)
