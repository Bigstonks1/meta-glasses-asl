# Selective prediction: transformer-hpl-vidaug-v1

Target precision 95%. tau chosen on val (clean); signer_lcb = 5% quantile over 1000 signer bootstrap resamples. AURC on val (lower is better). Test signers are unseen in training.

| Score | Rule | tau | Val AURC | Val prec. | Val cov. | clean prec. | clean cov. | clean signers ok | glasses_like prec. | glasses_like cov. | glasses_like signers ok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| msp | pooled | 0.6739 | 16.7e-3 | 95.06 | 89.67 | 91.08 | 85.18 | 2/11 | 86.42 | 71.67 | 1/11 |
| msp | signer_lcb | 0.7463 | 16.7e-3 | 96.39 | 87.57 | 92.40 | 81.41 | 2/11 | 88.03 | 66.93 | 1/11 |
| margin | pooled | 0.5072 | 16.4e-3 | 95.08 | 89.99 | 91.14 | 85.46 | 2/11 | 85.51 | 72.83 | 1/11 |
| margin | signer_lcb | 0.6855 | 16.4e-3 | 96.69 | 85.88 | 92.91 | 79.68 | 2/11 | 88.89 | 64.48 | 1/11 |
| pnorm (p=4) | pooled | 0.8294 | 16.0e-3 | 95.08 | 89.88 | 91.57 | 84.58 | 2/11 | 87.00 | 70.04 | 1/11 |
| pnorm (p=4) | signer_lcb | 0.8582 | 16.0e-3 | 96.57 | 85.99 | 93.23 | 79.30 | 3/11 | 89.96 | 62.85 | 1/11 |
| energy | pooled | 8.9427 | 21.5e-3 | 95.10 | 88.09 | 91.51 | 80.68 | 1/11 | 85.45 | 67.56 | 0/11 |
| energy | signer_lcb | 9.6096 | 21.5e-3 | 96.48 | 80.93 | 93.76 | 70.45 | 3/11 | 88.77 | 55.94 | 1/11 |
