# kaggle-islr-1st-scratch-vidaug-v1 vs transformer-hpl-vidaug-v1

Init: scratch. Epochs: 100. Batching: batch 64. tau = 0.6149 (val precision 0.9503, coverage 0.9125; selected on clean val for precision >= 0.95). Comparison-only model, never served.

Top-k accuracy (%) on the test clips both models were evaluated on, 95% bootstrap CIs (1000 clip-level resamples). Ext - ours: percentage points, 95% paired bootstrap.

| Condition | n | Ext top-1 | Ours top-1 | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 3184 | 85.93 (84.77-87.19) | 84.20 (82.95-85.49) | +1.73 (+0.47 to +2.95) | 96.80 (96.17-97.39) | 95.92 (95.29-96.64) | +0.88 (+0.13 to +1.60) |
| glasses_like | 3184 | 71.61 (70.01-73.18) | 72.14 (70.67-73.68) | -0.53 (-2.14 to +0.91) | 89.57 (88.57-90.61) | 89.98 (88.91-91.02) | -0.41 (-1.45 to +0.66) |

Recomputed top-1 on all of the run's clips vs its eval/<id>/results.csv:

- clean: 85.93 recomputed, 85.93 recorded (match)
- glasses_like: 71.61 recomputed, 71.61 recorded (match)
