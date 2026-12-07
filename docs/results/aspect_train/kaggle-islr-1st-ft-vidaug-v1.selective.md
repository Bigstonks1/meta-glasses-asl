# Selective prediction: kaggle-islr-1st-ft-vidaug-v1

Target precision 95%. tau chosen on val (clean, glasses_like, glasses_like_portrait_4x3); signer_lcb = 5% quantile over 1000 signer bootstrap resamples. AURC on val (lower is better). Test signers are unseen in training.

| Score | Rule | tau | Val AURC | Val prec. | Val cov. | clean prec. | clean cov. | clean signers ok | glasses_like prec. | glasses_like cov. | glasses_like signers ok | glasses_like_portrait prec. | glasses_like_portrait cov. | glasses_like_portrait signers ok | glasses_like_portrait_4x3 prec. | glasses_like_portrait_4x3 cov. | glasses_like_portrait_4x3 signers ok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| msp | pooled | 0.8451 | 22.3e-3 | 98.44 | 87.78 | 96.87 | 83.39 | 10/11 | 93.59 | 61.78 | 5/11 | 94.67 | 71.89 | 7/11 | 94.67 | 71.89 | 7/11 |
| msp | signer_lcb | 0.9157 | 22.3e-3 | 99.24 | 82.72 | 97.56 | 78.45 | 11/11 | 96.20 | 54.55 | 7/11 | 96.45 | 64.51 | 9/11 | 96.45 | 64.51 | 9/11 |
| margin | pooled | 0.7559 | 22.8e-3 | 98.67 | 87.04 | 96.92 | 82.69 | 10/11 | 93.64 | 61.75 | 5/11 | 94.83 | 71.07 | 6/11 | 94.83 | 71.07 | 6/11 |
| margin | signer_lcb | 0.8340 | 22.8e-3 | 99.24 | 83.46 | 97.51 | 79.46 | 11/11 | 95.11 | 57.19 | 7/11 | 95.87 | 66.90 | 8/11 | 95.87 | 66.90 | 8/11 |
| pnorm (p=6) | pooled | 0.9073 | 23.4e-3 | 98.41 | 86.30 | 96.94 | 82.10 | 10/11 | 93.44 | 61.78 | 4/11 | 94.96 | 70.35 | 7/11 | 94.96 | 70.35 | 7/11 |
| pnorm (p=6) | signer_lcb | 0.9285 | 23.4e-3 | 99.47 | 79.66 | 98.26 | 74.15 | 11/11 | 96.52 | 52.42 | 9/11 | 96.45 | 61.87 | 10/11 | 96.45 | 61.87 | 10/11 |
| energy | pooled | 15.5615 | 36.8e-3 | 96.95 | 86.30 | 94.95 | 80.87 | 6/11 | 91.75 | 49.84 | 1/11 | 93.23 | 62.59 | 4/11 | 93.23 | 62.59 | 4/11 |
| energy | signer_lcb | 17.5184 | 36.8e-3 | 97.57 | 73.76 | 96.51 | 67.53 | 9/11 | 95.15 | 33.67 | 6/11 | 95.60 | 46.36 | 6/11 | 95.60 | 46.36 | 6/11 |
