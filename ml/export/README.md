# Model export: ONNX -> TensorRT -> C++

The path from a trained model to a PASS/FAIL verdict in the C++ app.

```
ml/synthetic/render_nut.py     render the nut dataset from CAD     (desktop GPU, see ml/synthetic/)
ml/training/train_anomaly.py   train + evaluate + export ONNX      (desktop GPU)
ml/export/verify_onnx.py       check ONNX, build/check TensorRT    (desktop GPU)
ml/export/eval_views.py        combine the 3 cameras per nut       (desktop)
trtexec                        build the engine on the Jetson      (on the board)
aip_trt_infer / TrtClassifier  run the engine from C++
```

There are two models per backbone: **top** for the top camera and **side** shared by both side
cameras (ADR-0002 D6). Every command below takes `--view top` or `--view side`; the data root
defaults to `data/aip_synth_v0.2`.

**Splits (ADR-0002 D28).** `train` teaches the model what a good nut looks like. `calibration`
sets the PASS/FAIL threshold and is where every tuning choice is compared. `test_fresh` and
`test_stress` are **locked**: graded once, on the chosen model, at the end (step 3). Grading
them needs `--final`, and every such run is logged in `<data-root>/locked_access.log`. If a model
is changed after its locked results were seen, render new locked sets before trusting a pass.

## 1. Train and export

```bash
python ml/training/train_anomaly.py --view top --backbone resnet18
python ml/training/train_anomaly.py --view side --backbone resnet18
```

Writes `ml/runs/patchcore-resnet18/aip_synth_v0.2/<view>/` (git-ignored): checkpoint,
`weights/onnx/model.onnx` (+ `.onnx.data`) and `run_info.json` with the calibration metrics for
the experiment log. The threshold is fitted on the calibration split (anomalib's default would
take it from the test images). Leave out `--backbone` for PatchCore's default wide_resnet50_2
(`patchcore-default/...`): much larger, and not better here in v0.1.

## 2. Verify each view on calibration

```bash
R=ml/runs/patchcore-resnet18/aip_synth_v0.2
python ml/export/verify_onnx.py --view top  --onnx $R/top/weights/onnx/model.onnx     --tensorrt --include-hidden --scores-csv $R/top/scores_calibration.csv --save-ppm $R/top/ppm
python ml/export/verify_onnx.py --view side --onnx $R/side/weights/onnx/model.onnx     --tensorrt --include-hidden --scores-csv $R/side/scores_calibration.csv
```

Reports AUROC, accuracy and the detection rate per defect type for ONNX Runtime and TensorRT, how
far TensorRT's scores are from ONNX Runtime's, and saves a few images as `.ppm` for the C++
tool. `--include-hidden` also scores the defects that camera can't see, for step 2b only.
`--tensorrt` needs the `tensorrt` Python package (desktop only).

## 2b. Combine the cameras

```bash
python ml/export/eval_views.py --labels data/aip_synth_v0.2/labels.csv --split calibration     --scores $R/top/scores_calibration.csv $R/side/scores_calibration.csv     --out-json $R/combined_calibration.json
```

A nut FAILS if any of its three images scores 0.5 or more. Prints the detection rate per camera,
the per-nut result per defect type, and how many defective nuts no camera can see.
It judges the TensorRT FP16 scores (the CSV's `trt_score`, written when verify_onnx.py ran with
`--tensorrt`), since that is what the station runs; `--engine onnx` uses ONNX Runtime's instead.

## 3. Final grading on the locked tests (once)

```bash
for S in test_fresh test_stress; do
  for V in top side; do
    python ml/export/verify_onnx.py --view $V --onnx $R/$V/weights/onnx/model.onnx         --split $S --final --tensorrt --include-hidden --scores-csv $R/$V/scores_$S.csv
  done
  python ml/export/eval_views.py --labels data/aip_synth_v0.2/labels.csv --split $S       --scores $R/top/scores_$S.csv $R/side/scores_$S.csv --out-json $R/combined_$S.json
done
```

Pass mark per nut (ADR-0002 D27): test_fresh ≥95% of defective nuts caught and ≤5% of good nuts
failed; test_stress ≥90% and ≤10%.

## Model contract (fill into docs/interfaces.md once the teams agree)

| | |
| --- | --- |
| Input | `input`, 1x3x256x256 float32, RGB, 0-1, NCHW. Resize/normalization to ImageNet happens inside the model. |
| Outputs | `pred_score` [1] float32 (normalized, 0.5 = threshold), `pred_label` [1] bool, `anomaly_map` / `pred_mask` 1x1x256x256 |
| ONNX opset | 18 (anomalib 2.7's exporter; it could not convert down to 14) |

## 3. Build the engine on the target

TensorRT engines only run on the GPU model and TensorRT version that built them, so build on each
machine from the ONNX file (copy both `model.onnx` and `model.onnx.data`):

```bash
/usr/src/tensorrt/bin/trtexec --onnx=model.onnx --saveEngine=model.fp16.engine --fp16
```

On the desktop, `verify_onnx.py --tensorrt` already wrote `model.fp16.engine` next to the ONNX file.

Jetson notes:
- **Orin Nano (JetPack 6, TensorRT 10)**: opset 18 is supported.
- **Original Nano (JetPack 4.6, TensorRT 8.2)**: supports ONNX opset 13 at most, so this export will
  not load there. It would need an older anomalib/PyTorch exporter or a different model (ML-21).

## 4. Run from C++

Configure with TensorRT available (JetPack has it system-wide; elsewhere pass `-DTENSORRT_ROOT=...`),
then:

```bash
./build/src/app/aip_trt_infer $R/top/weights/onnx/model.fp16.engine $R/top/ppm/*.ppm
```

The C++ pipeline still runs a single classifier; running the top and side models over the three
camera images and combining their verdicts is a follow-up (see the 2026-12-07 devlog).

`aip::TrtClassifier` (`include/aip/trt_classifier.hpp`) is the same thing as a pipeline `Classifier`:
it takes the raw RGB frame, resizes it with `aip::to_model_input` and runs the engine. It builds
against TensorRT 8.x and 10.x.
