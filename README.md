# AIP – Autonomous Inspection Platform

A GPU-accelerated visual inspection station built by Code Coogs. A sensor triggers a camera, CUDA kernels preprocess the image, an ML model classifies the part as PASS or FAIL, a C++ dashboard shows the result, and an actuator sorts rejects. A core goal is measuring CPU vs. CUDA performance.

> Status: the nut inspection model is being trained and checked on images rendered from our CAD (synthetic set v0.2), before moving to real photos. The target device is the original Jetson Nano 4 GB; until it arrives, development runs on a desktop NVIDIA GPU. Progress: [docs/devlog/2026-12-07-nut-synthetic-data.txt](docs/devlog/2026-12-07-nut-synthetic-data.txt); decisions: [ADR-0002](docs/adr/0002-synthetic-nut-data-from-cad.md).

## Quick start

| I want to… | Do this |
| --- | --- |
| Build and test the C++ code | `cmake -S . -B build && cmake --build build -j && ctest --test-dir build` (details in [Build](#build-c)) |
| Set up the ML environment | In WSL: `python -m venv ~/venvs/aip-ml && source ~/venvs/aip-ml/bin/activate && pip install -r ml/requirements.txt` |
| Render the synthetic nut images | See [ml/synthetic/README.md](ml/synthetic/README.md) (Fusion STL export, then BlenderProc in WSL) |
| Train and check the models | Run the training dashboard (below) |
| Grade the locked final tests | Once, by hand: [ml/export/README.md](ml/export/README.md), section 3 |

### Training dashboard

One terminal screen that prepares the images, trains the top and side models, checks them with TensorRT and shows the calibration results, with a progress bar. From PowerShell:

```powershell
wsl -e bash -lc "source ~/venvs/aip-ml/bin/activate && cd /mnt/c/Users/admin/Downloads/aip-repo-skeleton/aip && python ml/dashboard/dashboard.py"
```

Keys: **p** pause, **r** resume, **s** stop, **q** quit. Add `--from train_side` (or another step) to start part-way. More in [ml/dashboard/README.md](ml/dashboard/README.md).

## Pipeline

```
sensor trigger -> capture -> CUDA preprocessing -> classification -> dashboard -> reject actuator -> log
```

## Repo layout

| Path | Owner team | Contents |
| --- | --- | --- |
| `src/app` | C++/Graphics | Main application entry point |
| `src/core` | C++/Graphics | Pipeline interfaces and orchestration |
| `src/cpu` | GPU/CUDA | CPU baseline implementations |
| `src/cuda` | GPU/CUDA | CUDA kernels |
| `src/ui` | C++/Graphics | ImGui/OpenGL dashboard (added in Phase 2) |
| `src/hal` | C++/Graphics + Hardware | Camera and serial (microcontroller) access |
| `include/aip` | All C++ | Public headers |
| `firmware/esp32` | Hardware & Robotics | Microcontroller firmware (PlatformIO) |
| `hardware` | Hardware & Robotics | CAD exports, wiring diagrams, BOM |
| `ml` | ML/Computer Vision | Training code, configs, notebooks, ONNX export |
| `data` | ML/Computer Vision | Dataset README only. Data lives in Google Drive |
| `benchmarks` | GPU/CUDA | Benchmark harness and result summaries |
| `tests` | All | Unit and integration tests |
| `docs` | All | Architecture, interfaces, setup, decisions (ADRs) |
| `deploy/jetson` | GPU/CUDA + C++ | Jetson notes (placeholder until the board arrives) |

## Build (C++)

Requirements: CMake 3.24+, a C++17 compiler. CUDA Toolkit is optional; without it the project builds CPU-only.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/src/app/aip
```

Force CPU-only: `-DAIP_ENABLE_CUDA=OFF`.

## ML environment

Training, rendering and the dashboard run in WSL (Ubuntu) with a desktop NVIDIA GPU:

```bash
python -m venv ~/venvs/aip-ml && source ~/venvs/aip-ml/bin/activate
pip install -r ml/requirements.txt
python ml/training/check_env.py   # confirms the GPU is visible
```

## Contributions and working rules

[CONTRIBUTING.md](CONTRIBUTING.md) lists who built what, with the commit for each piece, and the working rules. Short version: `main` must always build, no datasets or model weights in git, and big decisions go in `docs/adr/`. The nut CAD files and data are from Diego Salinas.

## Docs

- [Architecture](docs/architecture.md)
- [Interfaces between teams](docs/interfaces.md)
- [Development setup](docs/setup.md)
- [Jetson notes](docs/jetson.md)
- [Decision records](docs/adr/)
