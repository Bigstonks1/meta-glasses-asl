# Selective prediction: transformer-hpl-vidaug-aspect-v1

Target precision 95%. tau chosen on val (clean, glasses_like, glasses_like_portrait_4x3); signer_lcb = 5% quantile over 1000 signer bootstrap resamples. AURC on val (lower is better). Test signers are unseen in training.

| Score | Rule | tau | Val AURC | Val prec. | Val cov. | clean prec. | clean cov. | clean signers ok | glasses_like prec. | glasses_like cov. | glasses_like signers ok | glasses_like_portrait prec. | glasses_like_portrait cov. | glasses_like_portrait signers ok | glasses_like_portrait_4x3 prec. | glasses_like_portrait_4x3 cov. | glasses_like_portrait_4x3 signers ok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| msp | pooled | 0.8944 | 62.4e-3 | 97.43 | 69.76 | 96.25 | 59.45 | 8/11 | 93.35 | 41.55 | 3/11 | 88.42 | 29.30 | 1/11 | 95.39 | 46.29 | 7/11 |
| msp | signer_lcb | 0.9847 | 62.4e-3 | 99.73 | 38.99 | 99.04 | 29.46 | 11/11 | 98.50 | 16.71 | 11/11 | 96.55 | 7.29 | 8/11 | 98.55 | 19.54 | 11/11 |
| margin | pooled | 0.8420 | 62.9e-3 | 97.26 | 69.34 | 96.06 | 59.05 | 8/11 | 93.26 | 41.93 | 3/11 | 88.17 | 30.53 | 1/11 | 95.29 | 46.70 | 6/11 |
| margin | signer_lcb | 0.9785 | 62.9e-3 | 99.73 | 38.88 | 98.83 | 29.49 | 11/11 | 98.39 | 17.53 | 10/11 | 95.97 | 7.79 | 6/11 | 98.43 | 20.01 | 10/11 |
| pnorm (p=6) | pooled | 0.9742 | 62.2e-3 | 98.25 | 60.27 | 96.98 | 49.97 | 9/11 | 95.30 | 34.08 | 7/11 | 91.29 | 23.08 | 2/11 | 96.80 | 38.32 | 8/11 |
| pnorm (p=6) | signer_lcb | 0.9813 | 62.2e-3 | 98.81 | 53.00 | 98.18 | 43.03 | 10/11 | 97.10 | 28.14 | 10/11 | 94.04 | 17.40 | 5/11 | 97.95 | 32.10 | 10/11 |
| energy | pooled | 11.8454 | 82.5e-3 | 97.92 | 40.57 | 97.10 | 30.34 | 9/11 | 97.36 | 15.48 | 7/11 | 94.97 | 6.25 | 5/11 | 96.88 | 20.13 | 8/11 |
| energy | signer_lcb | 11.9281 | 82.5e-3 | 97.84 | 39.09 | 97.42 | 28.05 | 10/11 | 97.78 | 14.13 | 8/11 | 95.03 | 5.68 | 5/11 | 97.74 | 18.03 | 10/11 |
