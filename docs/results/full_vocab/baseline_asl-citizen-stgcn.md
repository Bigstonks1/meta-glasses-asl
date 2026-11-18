# asl-citizen-stgcn vs ours

ASL Citizen ST-GCN (released baseline). Trained on ASL Citizen train split (2,731 glosses, consented). License MIT. Shared signs: 2731/2731 (configs/baselines/asl-citizen-stgcn_vocab_full.csv). Test clips of shared signs: 32941.

Top-k accuracy (%) on the same clips, both restricted to the shared signs. Ext - ours: percentage points, 95% paired bootstrap CI.

| Condition | n | Ext top-1 | 95% CI | Ours top-1 | 95% CI | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 32941 | 59.53 | 58.98-60.05 | 63.80 | 63.28-64.33 | -4.27 (-4.85 to -3.71) | 82.70 | 84.11 | -1.41 (-1.85 to -1.00) |
