# Selective prediction: transformer-hpl-vidaug-v1-onnx-int8

Target precision 95%. tau chosen on val (clean, glasses_like, glasses_like_portrait_4x3); signer_lcb = 5% quantile over 1000 signer bootstrap resamples. AURC on val (lower is better). Test signers are unseen in training.

| Score | Rule | tau | Val AURC | Val prec. | Val cov. | clean prec. | clean cov. | clean signers ok | glasses_like prec. | glasses_like cov. | glasses_like signers ok | glasses_like_portrait prec. | glasses_like_portrait cov. | glasses_like_portrait signers ok | glasses_like_portrait_4x3 prec. | glasses_like_portrait_4x3 cov. | glasses_like_portrait_4x3 signers ok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| msp | pooled | 0.9018 | 44.1e-3 | 97.59 | 78.61 | 95.43 | 70.07 | 5/11 | 92.87 | 52.45 | 4/11 | 76.15 | 19.10 | 0/11 | 94.40 | 60.05 | 5/11 |
| msp | signer_lcb | 0.9505 | 44.1e-3 | 98.51 | 70.92 | 96.55 | 61.93 | 9/11 | 94.99 | 43.84 | 5/11 | 82.88 | 12.66 | 1/11 | 96.53 | 51.63 | 8/11 |
| margin | pooled | 0.8679 | 43.8e-3 | 97.68 | 77.34 | 95.57 | 69.50 | 6/11 | 93.06 | 52.01 | 5/11 | 76.51 | 19.25 | 0/11 | 94.45 | 59.39 | 5/11 |
| margin | signer_lcb | 0.9322 | 43.8e-3 | 98.51 | 70.50 | 96.47 | 62.28 | 8/11 | 95.21 | 43.91 | 5/11 | 82.21 | 13.07 | 0/11 | 96.47 | 51.54 | 8/11 |
| pnorm (p=4) | pooled | 0.9017 | 42.9e-3 | 97.66 | 76.50 | 95.50 | 69.03 | 7/11 | 93.82 | 50.31 | 5/11 | 81.42 | 16.39 | 0/11 | 95.52 | 57.54 | 8/11 |
| pnorm (p=4) | signer_lcb | 0.9184 | 42.9e-3 | 98.53 | 71.55 | 96.48 | 63.41 | 8/11 | 95.15 | 44.66 | 5/11 | 84.28 | 12.19 | 0/11 | 96.78 | 51.76 | 9/11 |
| energy | pooled | 10.8121 | 55.4e-3 | 98.37 | 58.17 | 96.47 | 48.05 | 8/11 | 95.04 | 33.57 | 6/11 | 80.97 | 7.76 | 0/11 | 96.09 | 40.95 | 7/11 |
| energy | signer_lcb | 12.1525 | 55.4e-3 | 99.46 | 19.60 | 98.09 | 13.16 | 9/11 | 99.03 | 9.74 | 10/11 | 97.56 | 1.29 | 10/11 | 98.55 | 13.03 | 10/11 |
