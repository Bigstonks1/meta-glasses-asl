# i3d-scratch-vidaug-v1 vs transformer-hpl-vidaug-v1

Init: scratch. Epochs: 12. Batching: batch 6; eval batch 6. tau = 1.0000 (val precision n/a, coverage 0.0000; selected on clean val for precision >= 0.95). Comparison-only model, never served.

Top-k accuracy (%) on the test clips both models were evaluated on, 95% bootstrap CIs (1000 clip-level resamples). Ext - ours: percentage points, 95% paired bootstrap.

| Condition | n | Ext top-1 | Ours top-1 | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 3184 | 0.79 (0.50-1.10) | 84.20 (82.95-85.49) | -83.42 (-84.74 to -82.10) | 2.54 (2.01-3.11) | 95.92 (95.29-96.64) | -93.37 (-94.22 to -92.53) |
| glasses_like | 3184 | 0.57 (0.31-0.82) | 72.14 (70.67-73.68) | -71.58 (-73.18 to -70.07) | 1.92 (1.48-2.42) | 89.98 (88.91-91.02) | -88.07 (-89.20 to -86.90) |

Recomputed top-1 on all of the run's clips vs its eval/<id>/results.csv:

- clean: 0.79 recomputed, 0.75 recorded (MISMATCH)
- glasses_like: 0.57 recomputed, 0.53 recorded (MISMATCH)
