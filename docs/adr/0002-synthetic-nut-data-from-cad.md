# ADR-0002: Train the nut inspection models on images rendered from our CAD

- Date: 2026-12-07
- Status: accepted
- Deciders: ML-CV team

## Context
The PatchCore → ONNX → TensorRT → C++ chain works on MVTec "bottle" (devlog 2026-11-09). The next
target is the part the station will actually inspect: a zinc-plated metal nut. There are no
photos of it yet because the station and cameras don't exist, but the team has Fusion CAD for an
ideal nut and five defective versions: cracked, cut, fold, missing hole and missing thread.

Two other data sources were considered and dropped:
- MVTec AD `metal_nut`: real photos, but of a different nut under a different camera.
- Kaggle "Nut Defect Classification (Synthetic)": someone else's nut, rendered some other way.

PatchCore learns what "normal" looks like from good images only and flags anything different, so
a model trained on another part or another camera learns little that transfers to ours.

## Decision
| # | Topic | Decision |
|---|---|---|
| D1 | Data source | Images rendered from our Fusion CAD only; MVTec and Kaggle are not used |
| D2 | Task | Good vs defective (PASS/FAIL), not object detection |
| D3 | Renderer | BlenderProc, run in WSL next to training |
| D4 | Part | Metal nut, zinc-plated (silver) |
| D5 | Cameras | Three cameras: top, and two side cameras 180° apart (revised from top + one side, see D22) |
| D6 | Models | One PatchCore model for the top view and one shared by both side cameras; a nut fails if any of its three images fails (revised from one model per view) |
| D7 | Placement | Fixture holds the nut in a fixed spot with the same face up; it can rotate about its axis |
| D8 | Background | Dark matte fixture |
| D9 | Defect vs view | Every defect is rendered in both views; results decide which camera catches which defect |
| D10 | Threads | Modelled as geometry in CAD, so "missing thread" differs from the ideal mesh |
| D11 | CAD export | A Fusion API script, run inside Fusion, exports the meshes |
| D12 | Meshes | `data/Nut_dataset/meshes/` (git-ignored, kept in Drive) |
| D13 | Camera spec | Unknown; 1920×1080 default, kept in a config file |
| D14 | Dataset size per view | train/good 200; test/good 40; 20 per defect type |
| D15 | Renders | `data/aip_synth_v0.1/` (git-ignored, kept in Drive) |
| D16 | Backbone | Train wide_resnet50_2 and resnet18 and compare |
| D17 | Real photos | A later phase tests on, then trains with, real station photos |
| D18 | Documentation | This ADR and `docs/devlog/2026-12-07-nut-synthetic-data.txt` are updated at each step |
| D19 | Version control | One commit per finished step on `Nguyen-Edit`, pushed to origin |
| D20 | Framing | Square 1024×1024 renders, tight on the nut (~85% of the frame); the station will crop a fixed square around the fixture spot |
| D21 | Defect masks | Each defect image gets a pixel mask from rendering the same pose with the ideal nut and marking pixels whose geometry differs; an empty mask means the defect is hidden in that view |
| D22 | Side coverage | A single side camera sees only 2–3 of the 6 flats, so far-side defects would be mislabelled; two side cameras 180° apart see every flat |
| D23 | Side angle | Side cameras tilted about 25° down, so they see the flats and the top chamfer |
| D24 | Crack defect | Kept as modelled although the mesh is within 0.07 mm of the ideal nut; the results show whether it is detectable |
| D25 | Nuts only | All non-nut training is removed: the MVTec code paths in `train_anomaly.py` and `verify_onnx.py`, the trained bottle model and its test images, and the local MVTec datasets. The planned bottle regression check is dropped. The MVTec version of the scripts stays in git history (9a009df). |

## Consequences
- The models match our part's geometry and our defect types before any hardware exists, and
  rendering produces as many labelled images as needed.
- **Domain gap:** renders are not photos. A model trained only on renders may flag every real photo
  as a defect, so D17 is required before the results can be trusted on the station.
- Two models (top, side) but three inferences per nut, one per camera. With the default backbone
  that is about 2 × 231 MB of engines, heavy for a 4 GB Jetson; D16 measures whether resnet18 is
  good enough.
- The C++ pipeline will need two `TrtClassifier` instances (top, side), a fixed square crop per
  camera (D20), and a combined verdict over three images (not done yet; follow-up).
- The hardware team needs three cameras instead of two (D5, D22).
- The camera, crop and lighting in the renders are guesses until the station is built (D13) and
  must be updated to match it.
