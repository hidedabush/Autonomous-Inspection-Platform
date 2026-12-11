# Contributing to AIP

This file records who built what in AIP, with each piece of work linked to its commit. The
reasoning behind the work is in [docs/adr/](docs/adr/) and the step-by-step history in
[docs/devlog/](docs/devlog/).

## Credits

| Who | Contribution |
| --- | --- |
| Nguyen Hang ([hidedabush](https://github.com/hidedabush)) | Repo, C++ pipeline and TensorRT classifier, ML training and evaluation, synthetic rendering pipeline, decisions and docs (details below) |
| Diego Salinas | The nut CAD files (the ideal nut and its cracked, cut, fold, missing-hole and missing-thread versions) and the data built from them |

## Work by Nguyen Hang

Newest first.

| Date | Work | Commit |
| --- | --- | --- |
| 2026-12-11 | Found why good nuts were failing: the model was trained on images resized one way and checked on images resized another. Added `ml/training/prepare_inputs.py` so training, checks and the C++ code all shrink images the same way; capped PatchCore's memory at 16,384 patches for the Jetson Nano; side model trained on 800 images. Calibration per nut: 99% of defects caught, 3% of good nuts failed (was 58% on the top camera). ADR-0002 D36-D40 | `1307a65` |
| 2026-12-11 | Terminal training dashboard (`ml/dashboard/`): runs the whole train-and-check pipeline with a progress bar, pause, resume and stop, and shows the results against the pass mark | `1307a65` |
| 2026-12-11 | README: project status, quick start table, dashboard command | `7be5d9c` |
| 2026-12-08 | PASS/FAIL threshold fitted on a separate calibration set; locked final tests that need `--final` and are logged on every use; per-nut verdict from TensorRT scores | `3a8dd98` |
| 2026-12-08 | Synthetic set v0.2: ring light per camera, low-angle light, four data splits (train, calibration, locked fresh test, locked stress test) and stress conditions; 4,230 images rendered | `37a34ef` |
| 2026-12-08 | v0.2 plan: root causes of the v0.1 false alarms, pass mark (at least 95% of defects caught, at most 5% of good nuts failed), data splits. ADR-0002 D26-D35 | `84b4426` |
| 2026-12-07 | First synthetic set (1,020 renders); top and side models trained with two backbones; resnet18 judges 88.6% of nuts right | `22602bc` |
| 2026-12-07 | Training and evaluation made nut-only; combined 3-camera verdict per nut (`ml/export/eval_views.py`) | `b53da60` |
| 2026-12-07 | BlenderProc render script and config: top and two side cameras, random pose, lighting and zinc finish, depth-based defect masks | `33ab40c` |
| 2026-12-07 | BlenderProc and Blender 4.2 set up in WSL, rendering on the GPU | `176ad72` |
| 2026-12-07 | Fusion script that exports the nut CAD files to STL | `81e17a2` |
| 2026-12-07 | Decision to train on images rendered from CAD (ADR-0002), devlog and data README | `369849d` |
| 2026-11-09 | Anomaly-detection training (`train_anomaly.py`), ONNX export and checks (`verify_onnx.py`), C++ TensorRT classifier (`TrtClassifier`), frame-to-model-input conversion (`to_model_input`) with unit tests, and the `aip_trt_infer` tool. FP16 engine: 100% on MVTec bottle at 6.9 ms per image | `9a009df` |
| 2026-11-08 | CMake: CUDA enabled correctly, compiler warnings for C++ only | `2d7e31f` |
| 2026-10-23 | Jira backlog for phases 1-5 (470 tasks across four teams) and a script that turns it into GitHub issues | `d427cba` |
| 2026-10-23 | MIT License | `56237ec` |
| 2026-10-19 | Project skeleton: repo layout for four teams, CMake build with optional CUDA, CPU and CUDA grayscale with a test, pipeline interfaces, CI, docs (architecture, interfaces, setup, Jetson), ADR-0001, firmware and hardware placeholders | `ace152b` |

## Working rules

- `main` always builds; a broken build is fixed before new work starts.
- Never commit datasets, model weights, videos or build folders. Large files go in the shared
  Google Drive, with the version recorded in `data/README.md`.
- Changing an interface in `docs/interfaces.md` needs sign-off from every team that uses it.
- Big decisions get a numbered record in `docs/adr/`; each finished step gets a devlog entry.
- C++17 formatted with `.clang-format`; Python formatted with `ruff format` and checked with
  `ruff check`.
