# kaggle-islr-1st-ft-vidaug-v1 vs transformer-hpl-vidaug-v1

Init: Kaggle ISLR weights. Epochs: 100. Batching: batch 64. tau = 0.4071 (val precision 0.9508, coverage 0.9852; selected on clean val for precision >= 0.95). Comparison-only model, never served.

Top-k accuracy (%) on the test clips both models were evaluated on, 95% bootstrap CIs (1000 clip-level resamples). Ext - ours: percentage points, 95% paired bootstrap.

| Condition | n | Ext top-1 | Ours top-1 | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 3184 | 90.23 (89.26-91.27) | 84.20 (82.95-85.49) | +6.03 (+4.62 to +7.41) | 98.46 (98.02-98.90) | 95.92 (95.29-96.64) | +2.54 (+1.88 to +3.20) |
| glasses_like | 3184 | 75.19 (73.68-76.60) | 72.14 (70.67-73.68) | +3.05 (+1.35 to +4.55) | 92.34 (91.43-93.31) | 89.98 (88.91-91.02) | +2.36 (+1.22 to +3.52) |

Recomputed top-1 on all of the run's clips vs its eval/<id>/results.csv:

- clean: 90.23 recomputed, 90.23 recorded (match)
- glasses_like: 75.19 recomputed, 75.19 recorded (match)
