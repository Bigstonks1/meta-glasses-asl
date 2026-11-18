# openhands-wlasl-slgcn (WLASL-trained) vs ours

OpenHands SL-GCN, WLASL-trained. Trained on WLASL2000 (WLASL-trained; evaluation-only exception, AGENTS.md). License Apache-2.0. Shared signs: 1385/2731 (configs/baselines/openhands-wlasl-slgcn_vocab_full.csv). Test clips of shared signs: 17023.

Top-k accuracy (%) on the same clips, both restricted to the shared signs. Ext - ours: percentage points, 95% paired bootstrap CI.

| Condition | n | Ext top-1 | 95% CI | Ours top-1 | 95% CI | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 17023 | 24.04 | 23.42-24.68 | 71.01 | 70.33-71.63 | -46.97 (-47.79 to -46.09) | 44.83 | 88.16 | -43.34 (-44.15 to -42.53) |
