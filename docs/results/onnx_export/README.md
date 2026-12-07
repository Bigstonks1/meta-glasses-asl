# ONNX export of the served model for the phone (2026-12-06)

The files in this folder are copied verbatim from script output. They contain aggregate metrics only.

- `fp32.parity.json`, `int8.parity.json`: from `asl_ml.onnx_export`.
- `*.selective.md`: from `asl_ml.selective`.

## Question

Can the phone run the served model (`transformer-hpl-vidaug-v1`, τ 0.9530) and give the same
decisions as the server? This is stage 2 of on-device recognition. Two variants were made:
fp32, and int8 for a smaller file.

## What was run

1. Export, and compare with `model.pt` on the clean val split (949 clips, all val signers):

   ```bash
   uv run --group onnx python -m asl_ml.onnx_export --model-dir $M/transformer-hpl-vidaug-v1
   ```

   `model.pt` is a TorchScript trace with a fused attention op that ONNX cannot export. The
   script rebuilds the eager model from `train_config.yaml` and loads the weights of `model.pt`,
   which include the temperature. int8 uses dynamic quantization from onnxruntime: the weights are
   int8 and the activations are quantized at run time.
2. Choose τ for each variant on val with the same rule as the served τ: MSP, signer-robust
   (`signer_lcb`), 95% target precision, on clean + `glasses_like` + corrected portrait val
   (`docs/results/aspect_train/`). The command is the same as in that README, with
   `--write-threshold msp:signer_lcb`. The test conditions were scored once with the chosen τ.
3. Write the phone bundles (`model.onnx`, `phone.json`) into `mobile/assets/models/classifier/`
   (gitignored):

   ```bash
   uv run --group onnx python -m asl_ml.onnx_export --model-dir $M/<id>-onnx-<variant> \
       --bundle-to ../mobile/assets/models/classifier/<variant>
   ```

## Results

| Variant | Size | Max prob. difference | Same top-1 | Same accept/fallback at 0.9530 | Val top-1 | τ |
|---|---:|---:|---:|---:|---:|---:|
| `model.pt` (served) | 13.5 MB | | | | 89.99% | 0.9530 |
| fp32 ONNX | 13.5 MB | 2.0e-6 | 100% | 100% | 89.99% | 0.9530 (served) |
| int8 ONNX | 3.6 MB | 0.126 | 99.58% | 99.26% | 89.78% | 0.9505 (own, val) |

1. **fp32 gives the server's decisions.** It agrees with `model.pt` on every val clip. A new τ
   selection on fp32 gives 0.95309. This is the served 0.95302 to four decimals: it is an observed
   score, and the scores differ in the sixth decimal. The fp32 bundle keeps the served τ.
2. **int8 needs its own τ.** At the served τ, 0.74% of the val decisions change. Its own τ
   (0.9505, chosen on val) gives test precision 96.55% clean, 94.99% `glasses_like` and 96.53%
   corrected portrait, at coverage 61.9%, 43.8% and 51.6%. fp32 at its τ gives 96.58%, 95.10% and
   96.81% (`transformer-hpl-vidaug-v1-onnx-fp32.selective.md`). On `glasses_like`, int8 is 0.01
   points below the 95% target. τ was not changed after the test numbers were seen.

## Limits

- One model, one seed. Phone timing is measured on the iPhone, not here.
- `glasses_like` is a simulation. Real glasses frames are still to be scored (PRD §8.2).

## More phone models (2026-12-06)

The app can also run two other models on the phone (PRD §17, "Model choice on the phone"):
`transformer-hpl-v1`, trained on webcam video only, and `kaggle-islr-1st-ft-vidaug-v1`. The export
supports the Kaggle ISLR 1st architecture: its input is `asl_ml.kaggle_islr.kaggle_input`,
(1, T, 708) for any T up to 384, so the ONNX model has a dynamic frame axis. Only fp32 is bundled.

```bash
uv run --group onnx python -m asl_ml.onnx_export --model-dir $M/transformer-hpl-v1
uv run --group onnx python -m asl_ml.onnx_export --model-dir $M/kaggle-islr-1st-ft-vidaug-v1
uv run --group onnx python -m asl_ml.onnx_export --model-dir $M/transformer-hpl-v1-onnx-fp32 \
    --bundle-to ../mobile/assets/models/classifier/webcam
uv run --group onnx python -m asl_ml.onnx_export --model-dir $M/kaggle-islr-1st-ft-vidaug-v1-onnx-fp32 \
    --bundle-to ../mobile/assets/models/classifier/kaggle
```

Parity on the clean val split (949 clips), from `*-fp32.parity.json`:

| Model | Size | Max prob. difference | Same top-1 | Same accept/fallback | τ |
|---|---:|---:|---:|---:|---:|
| `transformer-hpl-v1` fp32 | 13.5 MB | 1.7e-6 | 100% | 100% | 0.8103 |
| `kaggle-islr-1st-ft-vidaug-v1` fp32 | 7.4 MB | 2.8e-6 | 100% | 99.89% | 0.4071 |

One Kaggle val clip changes decision: its top score is within 3e-6 of τ. The phone's port of
`kaggle_input` is checked against the Python on synthetic landmarks
(`mobile/src/ondevice/classifier/__tests__/kaggle.fixture.json`).
