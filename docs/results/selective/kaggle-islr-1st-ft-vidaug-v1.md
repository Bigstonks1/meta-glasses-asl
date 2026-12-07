# Selective prediction: kaggle-islr-1st-ft-vidaug-v1

Target precision 95%. tau chosen on val (clean); signer_lcb = 5% quantile over 1000 signer bootstrap resamples. AURC on val (lower is better). Test signers are unseen in training.

| Score | Rule | tau | Val AURC | Val prec. | Val cov. | clean prec. | clean cov. | clean signers ok | glasses_like prec. | glasses_like cov. | glasses_like signers ok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| msp | pooled | 0.4071 | 5.1e-3 | 95.08 | 98.52 | 91.75 | 97.90 | 0/11 | 81.00 | 90.23 | 0/11 |
| msp | signer_lcb | 0.5672 | 5.1e-3 | 96.58 | 95.57 | 93.16 | 94.54 | 1/11 | 85.46 | 80.34 | 0/11 |
| margin | pooled | 0.0767 | 5.1e-3 | 95.05 | 98.00 | 91.45 | 98.05 | 0/11 | 78.88 | 93.37 | 0/11 |
| margin | signer_lcb | 0.2619 | 5.1e-3 | 96.78 | 95.05 | 93.34 | 94.32 | 2/11 | 83.90 | 82.88 | 0/11 |
| pnorm (p=8) | pooled | 0.8795 | 5.3e-3 | 95.08 | 98.52 | 91.71 | 97.80 | 0/11 | 79.35 | 92.93 | 0/11 |
| pnorm (p=8) | signer_lcb | 0.9164 | 5.3e-3 | 96.46 | 95.36 | 93.62 | 93.09 | 2/11 | 84.46 | 81.47 | 0/11 |
| energy | pooled | 11.3632 | 14.7e-3 | 95.05 | 97.89 | 91.42 | 97.05 | 0/11 | 82.95 | 82.73 | 0/11 |
| energy | signer_lcb | 14.3324 | 14.7e-3 | 96.30 | 91.15 | 93.85 | 87.81 | 4/11 | 89.33 | 60.65 | 1/11 |
