# openhands-wlasl-slgcn (WLASL-trained) vs ours

OpenHands SL-GCN, WLASL-trained. Trained on WLASL2000 (WLASL-trained; evaluation-only exception, AGENTS.md). License Apache-2.0. Shared signs: 222/250 (configs/baselines/openhands-wlasl-slgcn.csv). Test clips of shared signs: 2825.

Top-k accuracy (%) on the same clips, both restricted to the shared signs. Ext - ours: percentage points, 95% paired bootstrap CI.

| Condition | n | Ext top-1 | 95% CI | Ours top-1 | 95% CI | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 2825 | 40.25 | 38.30-42.02 | 85.27 | 84.00-86.58 | -45.03 (-46.90 to -43.01) | 62.87 | 96.46 | -33.59 (-35.36 to -31.89) |
| glasses_like | 2825 | 23.08 | 21.52-24.60 | 73.45 | 71.75-75.05 | -50.37 (-52.32 to -48.39) | 42.19 | 90.51 | -48.32 (-50.16 to -46.41) |
