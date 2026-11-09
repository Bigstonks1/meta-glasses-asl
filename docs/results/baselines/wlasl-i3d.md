# wlasl-i3d (WLASL-trained) vs ours

WLASL I3D (dxli94/WLASL, asl2000), WLASL-trained. Trained on WLASL2000 (WLASL-trained; evaluation-only exception, AGENTS.md). License C-UDA-1.0 (WLASL repository; I3D code from piergiaj/pytorch-i3d, Apache-2.0). Shared signs: 222/250 (configs/baselines/wlasl-i3d.csv). Test clips of shared signs: 2825.

Top-k accuracy (%) on the same clips, both restricted to the shared signs. Ext - ours: percentage points, 95% paired bootstrap CI.

| Condition | n | Ext top-1 | 95% CI | Ours top-1 | 95% CI | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 2825 | 11.15 | 10.05-12.39 | 82.51 | 81.13-83.89 | -71.36 (-73.10 to -69.63) | 27.08 | 95.12 | -68.04 (-69.91 to -66.34) |
| glasses_like | 2825 | 4.07 | 3.36-4.82 | 60.81 | 59.22-62.65 | -56.74 (-58.76 to -54.76) | 10.87 | 81.49 | -70.62 (-72.39 to -68.67) |
