# asl-citizen-i3d vs ours

ASL Citizen I3D (released baseline). Trained on ASL Citizen train split (2,731 glosses, consented). License MIT (I3D code from piergiaj/pytorch-i3d, Apache-2.0). Shared signs: 250/250 (configs/baselines/asl-citizen-i3d.csv). Test clips of shared signs: 3184.

Top-k accuracy (%) on the same clips, both restricted to the shared signs. Ext - ours: percentage points, 95% paired bootstrap CI.

| Condition | n | Ext top-1 | 95% CI | Ours top-1 | 95% CI | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 3184 | 85.33 | 84.14-86.56 | 81.56 | 80.21-82.88 | +3.77 (+2.26 to +5.28) | 97.20 | 94.72 | +2.48 (+1.60 to +3.42) |
| glasses_like | 3184 | 27.58 | 26.04-29.05 | 59.52 | 57.76-61.21 | -31.94 (-33.89 to -29.77) | 47.24 | 80.56 | -33.32 (-35.49 to -31.00) |
