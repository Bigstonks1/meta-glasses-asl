# asl-citizen-stgcn-scratch-vidaug-v1 vs transformer-hpl-vidaug-v1

Init: scratch. Epochs: 100. Batching: batch 64. tau = 0.8169 (val precision 0.9510, coverage 0.6670; selected on clean val for precision >= 0.95). Comparison-only model, never served.

Top-k accuracy (%) on the test clips both models were evaluated on, 95% bootstrap CIs (1000 clip-level resamples). Ext - ours: percentage points, 95% paired bootstrap.

| Condition | n | Ext top-1 | Ours top-1 | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 3184 | 73.18 (71.70-74.53) | 84.20 (82.95-85.49) | -11.02 (-12.50 to -9.58) | 91.08 (90.11-92.09) | 95.92 (95.29-96.64) | -4.84 (-5.78 to -3.86) |
| glasses_like | 3184 | 55.84 (54.24-57.73) | 72.14 (70.67-73.68) | -16.30 (-18.00 to -14.45) | 79.71 (78.39-81.06) | 89.98 (88.91-91.02) | -10.27 (-11.62 to -8.89) |

Recomputed top-1 on all of the run's clips vs its eval/<id>/results.csv:

- clean: 73.18 recomputed, 73.18 recorded (match)
- glasses_like: 55.84 recomputed, 55.84 recorded (match)
