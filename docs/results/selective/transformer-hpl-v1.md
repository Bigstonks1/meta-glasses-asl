# Selective prediction: transformer-hpl-v1

Target precision 95%. tau chosen on val (clean); signer_lcb = 5% quantile over 1000 signer bootstrap resamples. AURC on val (lower is better). Test signers are unseen in training.

| Score | Rule | tau | Val AURC | Val prec. | Val cov. | clean prec. | clean cov. | clean signers ok | glasses_like prec. | glasses_like cov. | glasses_like signers ok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| msp | pooled | 0.8103 | 23.6e-3 | 95.02 | 82.51 | 93.30 | 74.50 | 2/11 | 89.37 | 43.12 | 1/11 |
| msp | signer_lcb | 0.9209 | 23.6e-3 | 96.59 | 74.08 | 95.40 | 64.16 | 5/11 | 93.96 | 32.26 | 4/11 |
| margin | pooled | 0.7661 | 23.7e-3 | 95.12 | 81.98 | 93.61 | 73.74 | 3/11 | 89.55 | 43.00 | 1/11 |
| margin | signer_lcb | 0.9006 | 23.7e-3 | 96.59 | 74.08 | 95.37 | 64.45 | 5/11 | 94.01 | 33.04 | 4/11 |
| pnorm (p=4) | pooled | 0.9114 | 22.9e-3 | 95.06 | 83.14 | 92.91 | 77.10 | 2/11 | 85.62 | 49.59 | 1/11 |
| pnorm (p=4) | signer_lcb | 0.9498 | 22.9e-3 | 96.63 | 75.13 | 95.16 | 66.83 | 4/11 | 91.75 | 37.69 | 1/11 |
| energy | pooled | 8.6732 | 26.3e-3 | 95.01 | 78.08 | 93.59 | 68.15 | 3/11 | 93.34 | 33.01 | 3/11 |
| energy | signer_lcb | 9.1843 | 26.3e-3 | 96.31 | 71.44 | 94.96 | 60.49 | 3/11 | 95.59 | 26.35 | 5/11 |
