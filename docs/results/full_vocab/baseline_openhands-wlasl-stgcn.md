# openhands-wlasl-stgcn (WLASL-trained) vs ours

OpenHands ST-GCN, WLASL-trained. Trained on WLASL2000 (WLASL-trained; evaluation-only exception, AGENTS.md). License Apache-2.0. Shared signs: 1385/2731 (configs/baselines/openhands-wlasl-stgcn_vocab_full.csv). Test clips of shared signs: 17023.

Top-k accuracy (%) on the same clips, both restricted to the shared signs. Ext - ours: percentage points, 95% paired bootstrap CI.

| Condition | n | Ext top-1 | 95% CI | Ours top-1 | 95% CI | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 17023 | 13.55 | 13.06-14.05 | 71.01 | 70.33-71.63 | -57.46 (-58.19 to -56.61) | 30.42 | 88.16 | -57.75 (-58.49 to -56.98) |
