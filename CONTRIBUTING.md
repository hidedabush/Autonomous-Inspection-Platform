# Contributing to AIP

Who did what, one log per team member, newest first. Each entry ends with its commit. The
reasoning behind the work is in [docs/adr/](docs/adr/) and the step-by-step history in
[docs/devlog/](docs/devlog/).

## hidedabush (Nguyen Hang)

**2026-12-11**
- Found why good nuts were failing: training and the station resized images differently.
  Added `ml/training/prepare_inputs.py` so training, checks and the C++ code all shrink images
  the same way. Top-camera false alarms fell from 58% to 3% (`1307a65`)
- Capped the model's memory at 16,384 patches to fit the Jetson Nano's time budget; side model
  trained on 800 images, cutting its training from about 24 h to about 20 min (`1307a65`)
- Calibration result per nut: 99% of defects caught, 3% of good nuts failed (`1307a65`)
- Terminal training dashboard with progress bar, pause, resume and stop (`1307a65`)
- README: project status, quick start, dashboard command (`7be5d9c`)

**2026-12-08**
- PASS/FAIL threshold fitted on a separate calibration set; locked final tests that need
  `--final` and are logged on every use (`3a8dd98`)
- Synthetic set v0.2: ring light per camera, low-angle light, four data splits, stress
  conditions; 4,230 images rendered (`37a34ef`)
- v0.2 plan: causes of the v0.1 false alarms, the pass mark, the data splits (`84b4426`)

**2026-12-07**
- First synthetic set (1,020 renders); top and side models trained with two backbones;
  resnet18 judges 88.6% of nuts right (`22602bc`)
- Training and evaluation made nut-only; one combined verdict per nut from 3 cameras
  (`b53da60`)
- BlenderProc render script: top and two side cameras, random pose, lighting and zinc finish,
  defect masks (`33ab40c`)
- BlenderProc and Blender 4.2 set up in WSL, rendering on the GPU (`176ad72`)
- Fusion script that exports the nut CAD files to STL (`81e17a2`)
- Decision record for training on images rendered from CAD (ADR-0002) (`369849d`)

**2026-11-09**
- Model training, ONNX export and checks; C++ TensorRT classifier, frame-to-model-input
  conversion with unit tests, and the `aip_trt_infer` tool. 100% on MVTec bottle at 6.9 ms per
  image (`9a009df`)

**2026-11-08**
- CMake: CUDA enabled correctly, compiler warnings for C++ only (`2d7e31f`)

**2026-10-23**
- Jira backlog for phases 1-5 (470 tasks, four teams) and a script that turns it into GitHub
  issues (`d427cba`)
- MIT License (`56237ec`)

**2026-10-19**
- Project skeleton: repo layout for four teams, CMake build with optional CUDA, CPU and CUDA
  grayscale with a test, pipeline interfaces, CI, docs, ADR-0001, firmware and hardware
  placeholders (`ace152b`)

## Diego Salinas

**2026-12-05**
- The nut CAD files: the ideal nut and its cracked, cut, fold, missing-hole and missing-thread
  versions, and the data built from them

## Working rules

- `main` always builds; a broken build is fixed before new work starts.
- Never commit datasets, model weights, videos or build folders. Large files go in the shared
  Google Drive, with the version recorded in `data/README.md`.
- Changing an interface in `docs/interfaces.md` needs sign-off from every team that uses it.
- Big decisions get a numbered record in `docs/adr/`; each finished step gets a devlog entry.
- C++17 formatted with `.clang-format`; Python formatted with `ruff format` and checked with
  `ruff check`.
