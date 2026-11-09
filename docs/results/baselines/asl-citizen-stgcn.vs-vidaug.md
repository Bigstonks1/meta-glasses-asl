# asl-citizen-stgcn vs ours

ASL Citizen ST-GCN (released baseline). Trained on ASL Citizen train split (2,731 glosses, consented). License MIT. Shared signs: 250/250 (configs/baselines/asl-citizen-stgcn.csv). Test clips of shared signs: 3184.

Top-k accuracy (%) on the same clips, both restricted to the shared signs. Ext - ours: percentage points, 95% paired bootstrap CI.

| Condition | n | Ext top-1 | 95% CI | Ours top-1 | 95% CI | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 3184 | 81.60 | 80.28-82.88 | 84.20 | 82.91-85.43 | -2.61 (-4.02 to -1.16) | 94.38 | 95.92 | -1.54 (-2.39 to -0.72) |
| glasses_like | 3184 | 39.10 | 37.47-40.74 | 72.14 | 70.67-73.71 | -33.04 (-34.90 to -31.16) | 60.08 | 89.98 | -29.90 (-31.66 to -28.20) |
