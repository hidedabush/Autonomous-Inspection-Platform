# Data

Datasets are NOT stored in Git. They live in Google Drive › 02 Teams › ML-CV › Datasets.

| Dataset | Version | Location | Notes |
| --- | --- | --- | --- |
| MVTec AD | original | Drive | **Not used** since 2026-12-07 (ADR-0002 D25). CC BY-NC-SA 4.0, non-commercial use, cite in reports |
| AIP custom | v0.1 (planned) | Drive | Capture protocol in Drive |
| AIP nut CAD (Fusion) | v1 | Drive; local copy in `data/Nut_dataset/` | Ideal nut + cracked, cut, fold, missinghole, missingthread (.f3d/.f3z); STL exports in `meshes/` |
| AIP synthetic | v0.1 | Drive; local copy in `data/aip_synth_v0.1/` | BlenderProc renders of the CAD: top camera + two side cameras, random lights, train/test, defect masks; see ADR-0002 and `ml/synthetic/README.md` |
| AIP synthetic | v0.2 | Drive; local copy in `data/aip_synth_v0.2/` | As v0.1 but ring light per camera + low-angle ring, splits train / calibration / test_fresh / test_stress (the two tests are locked until the final grading, ADR-0002 D28) |
