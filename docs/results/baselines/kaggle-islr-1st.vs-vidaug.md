# kaggle-islr-1st vs ours

Kaggle ISLR 1st place (hoyso48), TFLite. Trained on Google Isolated Sign Language Recognition (Kaggle asl-signs, 250 signs, consented). License MIT. Shared signs: 220/250 (configs/baselines/kaggle-islr-1st.csv). Test clips of shared signs: 2710.

Top-k accuracy (%) on the same clips, both restricted to the shared signs. Ext - ours: percentage points, 95% paired bootstrap CI.

| Condition | n | Ext top-1 | 95% CI | Ours top-1 | 95% CI | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 2710 | 81.03 | 79.59-82.51 | 85.24 | 83.91-86.49 | -4.21 (-5.98 to -2.21) | 93.25 | 96.20 | -2.95 (-4.10 to -1.81) |
| glasses_like | 2710 | 67.31 | 65.39-68.82 | 73.06 | 71.44-74.87 | -5.76 (-7.86 to -3.62) | 86.90 | 90.37 | -3.47 (-4.94 to -1.96) |
