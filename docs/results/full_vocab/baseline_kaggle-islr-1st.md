# kaggle-islr-1st vs ours

Kaggle ISLR 1st place (hoyso48), TFLite. Trained on Google Isolated Sign Language Recognition (Kaggle asl-signs, 250 signs, consented). License MIT. Shared signs: 220/2731 (configs/baselines/kaggle-islr-1st_vocab_full.csv). Test clips of shared signs: 2710.

Top-k accuracy (%) on the same clips, both restricted to the shared signs. Ext - ours: percentage points, 95% paired bootstrap CI.

| Condition | n | Ext top-1 | 95% CI | Ours top-1 | 95% CI | Ext - ours top-1 | Ext top-5 | Ours top-5 | Ext - ours top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 2710 | 81.03 | 79.59-82.51 | 84.28 | 82.92-85.68 | -3.25 (-5.13 to -1.29) | 93.25 | 93.99 | -0.74 (-2.03 to +0.44) |
