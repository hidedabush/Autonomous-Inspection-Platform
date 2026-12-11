# ML / Computer Vision

| Folder | Contents |
| --- | --- |
| `notebooks/` | Exploration (clear outputs before committing) |
| `training/` | Training and evaluation scripts |
| `configs/` | Model and dataset configs |
| `export/` | ONNX export scripts |

Plan: nuts only. Traditional CV baseline -> PatchCore (anomalib) trained on images rendered from our nut CAD, a top model and a side model -> test and retrain on real station photos -> export ONNX -> TensorRT. MVTec AD is no longer used (ADR-0002 D25). Decisions: `docs/adr/0002-synthetic-nut-data-from-cad.md`; progress: `docs/devlog/2026-12-07-nut-synthetic-data.txt`.
Every reported result records dataset version, split and metrics in the experiment log (Drive › ML-CV › Models & Experiments).
