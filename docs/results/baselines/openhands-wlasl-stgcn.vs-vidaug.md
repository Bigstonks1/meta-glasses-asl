# openhands-wlasl-stgcn (WLASL-trained) vs ours

OpenHands ST-GCN, WLASL-trained. Trained on WLASL2000 (WLASL-trained; evaluation-only exception, AGENTS.md). License Apache-2.0. Shared signs: 222/250 (configs/baselines/openhands-wlasl-stgcn.csv). Test clips of shared signs: 2825.

Top-k accuracy (%) on the same clips, both restricted to the shared signs. Ext - ours: percentage points, 95% paired bootstrap CI.

| Condition | n | Ext top-1 | 95% CI | Ours top-1 | 95% CI | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 2825 | 28.32 | 26.76-29.95 | 85.27 | 84.00-86.58 | -56.96 (-58.83 to -54.87) | 52.39 | 96.46 | -44.07 (-45.95 to -42.23) |
| glasses_like | 2825 | 10.80 | 9.63-11.96 | 73.45 | 71.75-75.05 | -62.65 (-64.42 to -60.71) | 28.35 | 90.51 | -62.16 (-63.82 to -60.28) |
