# openhands-slgcn-scratch-e100-vidaug-v1 vs transformer-hpl-vidaug-v1

Init: scratch. Epochs: 100. Batching: batch 32; max 4800 frames/batch, length-grouped. tau = 0.8000 (val precision 0.9506, coverage 0.7682; selected on clean val for precision >= 0.95). Comparison-only model, never served.

Top-k accuracy (%) on the test clips both models were evaluated on, 95% bootstrap CIs (1000 clip-level resamples). Ext - ours: percentage points, 95% paired bootstrap.

| Condition | n | Ext top-1 | Ours top-1 | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 3184 | 82.63 (81.34-83.95) | 84.20 (82.95-85.49) | -1.57 (-3.02 to -0.25) | 95.70 (94.97-96.39) | 95.92 (95.29-96.64) | -0.22 (-0.97 to +0.50) |
| glasses_like | 3184 | 63.60 (62.00-65.20) | 72.14 (70.67-73.68) | -8.54 (-10.24 to -6.85) | 84.92 (83.64-86.12) | 89.98 (88.91-91.02) | -5.06 (-6.31 to -3.93) |

Recomputed top-1 on all of the run's clips vs its eval/<id>/results.csv:

- clean: 82.63 recomputed, 82.63 recorded (match)
- glasses_like: 63.60 recomputed, 63.60 recorded (match)
