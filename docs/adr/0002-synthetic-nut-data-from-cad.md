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

### Update 2026-12-08: synthetic set v0.2 and an independent test
The v0.1 models caught almost every defect but wrongly failed 37.5% of good nuts (resnet18, per
nut), and the top view separated poorly (image AUROC ~0.85). Three causes: (1) anomalib's
`Folder` default takes its validation images from the test set and fits the PASS/FAIL threshold
there, so the test was not independent of the threshold; (2) the random lights put glare on the
flat zinc face that changes the image more than the defects do; (3) 200 good training images per
view are few for that much lighting variety.

| # | Topic | Decision |
|---|---|---|
| D26 | Priority | A missed defect and a wrongly failed good nut count equally |
| D27 | Pass mark (per nut) | Locked fresh test: ≥95% of defective nuts caught and ≤5% of good nuts failed. Locked stress test: ≥90% and ≤10% |
| D28 | Data splits | Four splits, each with its own seed so no pose repeats: train (good only), calibration (threshold and every tuning choice), test_fresh and test_stress (locked: graded once, at the end). If a model is changed after the locked sets are seen, new locked sets are rendered before a pass counts |
| D29 | Lighting | One diffused ring light around each camera lens, fixed in place, with small brightness variation; replaces the random lights (D8 fixture unchanged). The station is built with the same |
| D30 | Camera angles | Unchanged from D20–D23, so any change in the results comes from the lighting and data |
| D31 | Backbone | resnet18 only (it beat wide_resnet50_2 on false alarms, size and speed in v0.1); wide_resnet50_2 only if resnet18 can't reach D27. Every candidate is graded through TensorRT FP16, the runtime the C++ side uses |
| D32 | Size of v0.2 | ~1,400 poses (~4 h render): train 800 good; calibration 100 good + 20 per defect; test_fresh 100 good + 30 per defect; test_stress 60 good + 20 per defect |
| D33 | Stress test | test_stress uses conditions never seen in training (ring brightness, light colour, small camera misplacement, defocus, sensor noise, zinc and fixture shade outside the training range) as a stand-in for real-world surprises |
| D34 | Strobing | All three ring lights are on for every image; the cameras fire together, so each image also shows the other rings' reflections |
| D35 | Low-angle light | A low ring light around the fixture (upright band, 35 mm radius, 1–10 mm high) lights the hex flats, which the camera rings alone left nearly black in the side views. The station needs it too |

### Update 2026-12-11: station constraints and one shared image preparation
The first v0.2 top model still wrongly failed 58% of good calibration nuts, although anomalib's
own evaluation gave AUROC 0.999. The cause was the resize: the exported model shrinks its input
with torchvision (bilinear + antialias) during training, while verify_onnx.py and the C++ code
(`aip::to_model_input`) shrink with area averaging. Feeding the same ONNX model torchvision-resized
images gave 1% false alarms; area-resized ones gave 61%.

| # | Topic | Decision |
|---|---|---|
| D36 | Target device | The original NVIDIA Jetson Nano 4 GB (JetPack 4.6, TensorRT 8.2). Engines are built on the device; the exported ONNX must load in TensorRT 8.2 |
| D37 | Time budget | Under 1 s per nut for the three images. PatchCore's memory bank is capped at 16,384 patches per model, which sets the scoring time regardless of training-set size |
| D38 | Room light | The station has a cover that blocks room light. Lighting tolerance only has to cover ring-light ageing and differences between units, so any brightness augmentation stays mild |
| D39 | Image preparation | One preparation everywhere: a fixed square crop per camera (the whole frame for the renders), then area-average (`cv2.INTER_AREA`) to 256 × 256. Training images are pre-shrunk this way (`ml/training/prepare_inputs.py`), so the model's internal resize is a no-op and training, verification and the Jetson see identical pixels |
| D40 | Side training set | The shared side model trains on one camera per pose (even poses camera a, odd poses b): 800 images, like the top model. Calibration and the tests keep both side cameras |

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
- v0.2: the station needs a ring light per camera (D29) and a low-angle ring around the fixture
  (D35). Metrics reported before the locked sets
  are opened come from the calibration split only, and the locked results are the ones that
  decide whether to move on to real photos (D27, D28).
- D39: the real 1080p cameras need their crop box measured once on the station, applied in C++
  before `aip::to_model_input`, and passed to `prepare_inputs.py --crop` for any training images.
