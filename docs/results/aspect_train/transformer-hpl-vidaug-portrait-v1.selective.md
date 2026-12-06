# Selective prediction: transformer-hpl-vidaug-portrait-v1

Target precision 95%. tau chosen on val (clean, glasses_like, glasses_like_portrait_4x3); signer_lcb = 5% quantile over 1000 signer bootstrap resamples. AURC on val (lower is better). Test signers are unseen in training.

| Score | Rule | tau | Val AURC | Val prec. | Val cov. | clean prec. | clean cov. | clean signers ok | glasses_like prec. | glasses_like cov. | glasses_like signers ok | glasses_like_portrait prec. | glasses_like_portrait cov. | glasses_like_portrait signers ok | glasses_like_portrait_4x3 prec. | glasses_like_portrait_4x3 cov. | glasses_like_portrait_4x3 signers ok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| msp | pooled | 0.8953 | 43.2e-3 | 97.23 | 79.98 | 95.73 | 70.60 | 6/11 | 92.93 | 53.74 | 2/11 | 79.78 | 23.15 | 0/11 | 94.22 | 61.37 | 4/11 |
| msp | signer_lcb | 0.9528 | 43.2e-3 | 98.07 | 70.92 | 97.04 | 60.55 | 8/11 | 95.30 | 44.13 | 3/11 | 84.31 | 15.61 | 0/11 | 96.29 | 51.63 | 7/11 |
| margin | pooled | 0.8488 | 43.0e-3 | 97.12 | 80.51 | 95.97 | 70.95 | 6/11 | 92.72 | 53.93 | 2/11 | 78.18 | 24.18 | 0/11 | 94.11 | 61.34 | 4/11 |
| margin | signer_lcb | 0.9463 | 43.0e-3 | 98.30 | 68.18 | 97.49 | 58.89 | 10/11 | 95.68 | 42.21 | 4/11 | 85.71 | 14.29 | 0/11 | 96.75 | 49.25 | 8/11 |
| pnorm (p=6) | pooled | 0.9763 | 40.6e-3 | 97.48 | 79.35 | 95.89 | 71.11 | 6/11 | 92.84 | 53.52 | 2/11 | 78.73 | 24.65 | 0/11 | 94.73 | 60.18 | 6/11 |
| pnorm (p=6) | signer_lcb | 0.9886 | 40.6e-3 | 98.31 | 68.49 | 97.32 | 61.02 | 9/11 | 94.89 | 42.40 | 3/11 | 85.95 | 14.98 | 1/11 | 96.99 | 49.12 | 10/11 |
| energy | pooled | 10.5241 | 54.4e-3 | 97.27 | 65.54 | 96.37 | 52.73 | 8/11 | 93.91 | 39.16 | 4/11 | 81.00 | 12.56 | 0/11 | 94.90 | 48.68 | 7/11 |
| energy | signer_lcb | 12.8490 | 54.4e-3 | 100.00 | 4.21 | 98.77 | 2.54 | 10/11 | 100.00 | 2.20 | 9/11 | 90.91 | 0.35 | 6/11 | 98.96 | 3.02 | 10/11 |
