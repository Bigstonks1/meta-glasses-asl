# Selective prediction: transformer-hpl-vidaug-v1-onnx-fp32

Target precision 95%. tau chosen on val (clean, glasses_like, glasses_like_portrait_4x3); signer_lcb = 5% quantile over 1000 signer bootstrap resamples. AURC on val (lower is better). Test signers are unseen in training.

| Score | Rule | tau | Val AURC | Val prec. | Val cov. | clean prec. | clean cov. | clean signers ok | glasses_like prec. | glasses_like cov. | glasses_like signers ok | glasses_like_portrait prec. | glasses_like_portrait cov. | glasses_like_portrait signers ok | glasses_like_portrait_4x3 prec. | glasses_like_portrait_4x3 cov. | glasses_like_portrait_4x3 signers ok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| msp | pooled | 0.9052 | 43.7e-3 | 97.72 | 78.61 | 95.68 | 69.79 | 6/11 | 93.06 | 52.07 | 5/11 | 77.10 | 18.66 | 0/11 | 94.23 | 59.83 | 5/11 |
| msp | signer_lcb | 0.9531 | 43.7e-3 | 98.51 | 70.71 | 96.58 | 61.46 | 9/11 | 95.10 | 43.62 | 5/11 | 83.64 | 12.09 | 1/11 | 96.81 | 51.13 | 8/11 |
| margin | pooled | 0.8705 | 43.5e-3 | 98.22 | 76.82 | 95.74 | 69.35 | 6/11 | 93.41 | 51.98 | 5/11 | 76.68 | 19.13 | 0/11 | 94.51 | 59.48 | 5/11 |
| margin | signer_lcb | 0.9268 | 43.5e-3 | 98.53 | 71.65 | 96.51 | 62.97 | 8/11 | 95.04 | 44.94 | 5/11 | 81.86 | 13.85 | 0/11 | 96.19 | 52.76 | 7/11 |
| pnorm (p=4) | pooled | 0.9021 | 42.4e-3 | 97.92 | 76.08 | 95.67 | 68.88 | 7/11 | 94.12 | 50.19 | 5/11 | 81.77 | 16.36 | 0/11 | 95.56 | 57.35 | 8/11 |
| pnorm (p=4) | signer_lcb | 0.9194 | 42.4e-3 | 98.52 | 71.13 | 96.66 | 63.07 | 9/11 | 95.12 | 44.41 | 5/11 | 84.74 | 11.93 | 0/11 | 97.00 | 51.38 | 9/11 |
| energy | pooled | 10.8283 | 54.7e-3 | 98.55 | 57.96 | 96.84 | 47.77 | 8/11 | 95.12 | 33.45 | 6/11 | 81.67 | 7.54 | 0/11 | 96.14 | 40.70 | 7/11 |
| energy | signer_lcb | 13.0194 | 54.7e-3 | 100.00 | 2.63 | 96.08 | 1.60 | 8/11 | 100.00 | 1.26 | 8/11 | 100.00 | 0.28 | 4/11 | 98.18 | 1.73 | 9/11 |
