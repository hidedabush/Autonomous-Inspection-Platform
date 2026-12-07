# ML / Computer Vision

| Folder | Contents |
| --- | --- |
| `notebooks/` | Exploration (clear outputs before committing) |
| `training/` | Training and evaluation scripts |
| `configs/` | Model and dataset configs |
| `export/` | ONNX export scripts |

Plan: traditional CV baseline -> PatchCore (anomalib), proven on MVTec AD bottle -> train on images rendered from our nut CAD, one model per camera view (top, side) -> test and retrain on real station photos -> export ONNX -> TensorRT. Decisions: `docs/adr/0002-synthetic-nut-data-from-cad.md`; progress: `docs/devlog/2026-12-07-nut-synthetic-data.txt`.
Every reported result records dataset version, split and metrics in the experiment log (Drive › ML-CV › Models & Experiments).
