# openhands-stgcn-wlasl-ft-vidaug-v1 [WLASL-initialized] vs transformer-hpl-vidaug-v1

Init: WLASL weights. Epochs: 100. Batching: batch 64; max 14400 frames/batch, length-grouped. tau = 0.8600 (val precision 0.9513, coverage 0.4542; selected on clean val for precision >= 0.95). Comparison-only model, never served.

Top-k accuracy (%) on the test clips both models were evaluated on, 95% bootstrap CIs (1000 clip-level resamples). Ext - ours: percentage points, 95% paired bootstrap.

| Condition | n | Ext top-1 | Ours top-1 | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 3184 | 66.93 (65.39-68.53) | 84.20 (82.95-85.49) | -17.27 (-18.94 to -15.48) | 86.53 (85.43-87.75) | 95.92 (95.29-96.64) | -9.39 (-10.55 to -8.20) |
| glasses_like | 3184 | 41.36 (39.63-43.18) | 72.14 (70.67-73.68) | -30.78 (-32.69 to -28.77) | 67.96 (66.39-69.54) | 89.98 (88.91-91.02) | -22.02 (-23.65 to -20.35) |

Recomputed top-1 on all of the run's clips vs its eval/<id>/results.csv:

- clean: 66.93 recomputed, 66.93 recorded (match)
- glasses_like: 41.36 recomputed, 41.36 recorded (match)
