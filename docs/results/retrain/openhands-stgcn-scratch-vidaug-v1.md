# openhands-stgcn-scratch-vidaug-v1 vs transformer-hpl-vidaug-v1

Init: scratch. Epochs: 100. Batching: batch 64; max 14400 frames/batch, length-grouped. tau = 0.8650 (val precision 0.9509, coverage 0.5574; selected on clean val for precision >= 0.95). Comparison-only model, never served.

Top-k accuracy (%) on the test clips both models were evaluated on, 95% bootstrap CIs (1000 clip-level resamples). Ext - ours: percentage points, 95% paired bootstrap.

| Condition | n | Ext top-1 | Ours top-1 | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 3184 | 72.39 (70.89-73.90) | 84.20 (82.95-85.49) | -11.81 (-13.41 to -10.11) | 91.17 (90.23-92.12) | 95.92 (95.29-96.64) | -4.74 (-5.81 to -3.74) |
| glasses_like | 3184 | 51.51 (49.84-53.27) | 72.14 (70.67-73.68) | -20.63 (-22.39 to -18.88) | 77.67 (76.29-79.11) | 89.98 (88.91-91.02) | -12.31 (-13.76 to -10.93) |

Recomputed top-1 on all of the run's clips vs its eval/<id>/results.csv:

- clean: 72.39 recomputed, 72.39 recorded (match)
- glasses_like: 51.51 recomputed, 51.51 recorded (match)
