"""Train the nut anomaly-detection model for one camera view, evaluate it and export ONNX.

The station sees each nut with three cameras: top, side a and side b. There are two models: one
for the top view and one shared by both side cameras (docs/adr/0002-synthetic-nut-data-from-cad.md,
D5/D6). --view picks which one to train.

Data layout (written by ml/synthetic/render_nut.py, see ml/synthetic/README.md):
  <data-root>/<view>/train/good                     good nuts, the only training data
  <data-root>/<view>/calibration/good, /<defect>    sets the PASS/FAIL threshold (see below)
  <data-root>/<view>/ground_truth/calibration/<defect>   pixel masks of those defects
  <data-root>/<view>/test_fresh/..., test_stress/...     LOCKED tests: never read here
  <data-root>/<view>/hidden/...                     defects this view can't see: not used here

The PASS/FAIL threshold and the score scaling are fitted on the calibration split only
(ADR-0002 D28). anomalib's default would carve its validation set out of the test images, so
the threshold would be tuned on the images it is then graded on; here validation and test are
both the calibration split, and the locked tests stay unseen until ml/export/verify_onnx.py
grades them at the end. The metrics this script prints are therefore calibration metrics.

Training images must already be at the model input size, shrunk with area averaging by
ml/training/prepare_inputs.py (default data root data/aip_synth_v0.2_256). The model's own resize
is then a no-op, so it sees the same pixels as verify_onnx.py and the C++ station code
(aip::to_model_input); a resize mismatch caused most v0.2 false alarms (devlog step 9).

PatchCore's memory bank is capped at --memory-size patches (default 16384) instead of a fixed
share of all training patches: it sets the scoring time on the Jetson Nano (ADR-0002 D37) and
keeps the coreset search inside the training GPU's memory.

The exported model contains anomalib's pre- and post-processing, so its input is an RGB image
scaled to 0-1 (NCHW float32) and its `pred_score` output is normalized so that 0.5 is the
PASS/FAIL threshold. See ml/export/README.md for the next steps (verify, TensorRT).

Examples, from the repo root:
  python ml/training/prepare_inputs.py --src data/aip_synth_v0.2 --size 256
  python ml/training/train_anomaly.py --view top
  python ml/training/train_anomaly.py --view side --backbone resnet18
"""

import argparse
import json
from pathlib import Path

import cv2
from anomalib.data import Folder
from anomalib.deploy import ExportType
from anomalib.engine import Engine
from anomalib.models import Padim, Patchcore

# Models selectable with --model. Both learn only from defect-free ("good") images, so no
# defect labels are needed:
# - PatchCore stores features of normal image patches in a memory bank and scores a new image
#   by how far its patches are from the closest stored ones. The most accurate of the two, but
#   the memory bank makes the model large (about 230 MB with the default backbone).
# - PaDiM fits a Gaussian per patch position instead. Smaller and faster, usually less accurate.
MODELS = {"patchcore": Patchcore, "padim": Padim}


CALIBRATION = "calibration"
# Feature-map stride of the layers PatchCore uses (layer2 + layer3, upsampled to layer2's grid):
# a 256 px input gives a 32 x 32 grid, so 1024 patches per image go into the memory bank.
PATCH_STRIDE = 8


def check_input_size(folder: Path, size: int) -> int:
    """Count the training images and make sure they are already at the model input size."""
    files = sorted(folder.glob("*.png"))
    if not files:
        raise SystemExit(f"no training images in {folder}")
    h, w = cv2.imread(str(files[0])).shape[:2]
    if (h, w) != (size, size):
        raise SystemExit(
            f"{files[0]} is {w}x{h}, not {size}x{size}: run ml/training/prepare_inputs.py first"
        )
    return len(files)


def nut_datamodule(root: Path, view: str, workers: int) -> Folder:
    """anomalib's Folder datamodule over one view of the synthetic nut set: trains on
    train/good, fits the threshold on the calibration split and evaluates on it too."""
    cat = root / view
    calib = cat / CALIBRATION
    if not calib.is_dir():
        raise SystemExit(f"{calib} not found: render a v0.2-style dataset with splits")
    defects = sorted(d.name for d in calib.iterdir() if d.is_dir() and d.name != "good")
    if not defects:
        raise SystemExit(f"{calib} has no defect folders besides good/")
    # Masks only if every defect type has them: anomalib pairs masks with images in sorted
    # path order, so a partial set would attach masks to the wrong images. Like the image
    # folders, they are given relative to root: anomalib joins them to root itself, so a path
    # that already starts with the data root would be doubled.
    mask_dirs = [f"ground_truth/{CALIBRATION}/{d}" for d in defects]
    masks = mask_dirs if all((cat / m).is_dir() for m in mask_dirs) else None
    return Folder(
        name=view,
        root=cat,
        normal_dir="train/good",
        normal_test_dir=f"{CALIBRATION}/good",
        abnormal_dir=[f"{CALIBRATION}/{d}" for d in defects],
        mask_dir=masks,
        # Validation (where anomalib fits the threshold and score scaling) is the whole
        # calibration split, not a share of the test images (anomalib's default).
        val_split_mode="same_as_test",
        train_batch_size=32,
        eval_batch_size=32,
        num_workers=workers,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/aip_synth_v0.2_256"),
        help="Prepared nut dataset (prepare_inputs.py), the one holding top/ and side/",
    )
    ap.add_argument("--view", choices=["top", "side"], required=True)
    ap.add_argument("--model", choices=sorted(MODELS), default="patchcore")
    # The backbone is the pretrained CNN that turns image patches into feature vectors.
    # PatchCore defaults to wide_resnet50_2; resnet18 is far smaller, which matters on a Jetson.
    ap.add_argument(
        "--backbone",
        help="Override the default backbone, e.g. resnet18 for a lighter Jetson model",
    )
    # The exported model takes square images of this size. The C++ side resizes camera frames
    # to it with aip::to_model_input, so both sides must agree on it.
    ap.add_argument(
        "--image-size", type=int, default=256, help="Square ONNX input size"
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("ml/runs"),
        help="Run folder root (git-ignored)",
    )
    ap.add_argument(
        "--memory-size",
        type=int,
        default=16384,
        help="PatchCore memory bank size in patches (sets Jetson scoring time)",
    )
    # Background processes that load images while the GPU works.
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    # Only pass a backbone when one was given, so each model keeps its own default otherwise.
    size = (a.image_size, a.image_size)
    n_train = check_input_size(a.data_root / a.view / "train" / "good", a.image_size)
    model_kwargs = {"backbone": a.backbone} if a.backbone else {}
    model_kwargs["pre_processor"] = MODELS[a.model].configure_pre_processor(
        image_size=size
    )
    ratio = None
    if a.model == "patchcore":
        # Share of all training patches to keep so the memory bank holds --memory-size of them.
        patches = n_train * (a.image_size // PATCH_STRIDE) ** 2
        ratio = min(1.0, a.memory_size / patches)
        model_kwargs["coreset_sampling_ratio"] = ratio
    model = MODELS[a.model](**model_kwargs)
    datamodule = nut_datamodule(a.data_root, a.view, a.workers)

    # Everything from this run lands in one git-ignored folder: Lightning checkpoints, the
    # exported ONNX file and run_info.json, at
    #   ml/runs/<model>-<backbone>/<dataset>/<view>   e.g. patchcore-resnet18/aip_synth_v0.1/top
    dataset = a.data_root.name
    run_dir = a.out / f"{a.model}-{a.backbone or 'default'}" / dataset / a.view
    engine = Engine(default_root_dir=run_dir)
    # For PatchCore, "fit" is a single pass over the good images that fills the memory bank;
    # there is no gradient training. anomalib also sets the PASS/FAIL threshold here.
    engine.fit(model=model, datamodule=datamodule)
    # Scores the test images and returns metrics such as image_AUROC and pixel_AUROC.
    metrics = engine.test(model=model, datamodule=datamodule)[0]

    # Fully static shapes (batch 1): anomalib otherwise traces a dynamic batch with an example
    # batch of 2, which the exporter can bake in. TensorRT is simplest with fixed shapes anyway.
    # The exported graph includes anomalib's resize + ImageNet normalization on the way in and
    # its score normalization on the way out, so callers only feed RGB pixels scaled to 0-1.
    onnx_path = engine.export(
        model=model,
        export_type=ExportType.ONNX,
        export_root=run_dir,
        input_size=size,
        onnx_kwargs={"dynamic_shapes": None},
    )

    # Record what produced this model, for the experiment log in Drive.
    info = {
        "dataset": dataset,
        "data_root": str(a.data_root),
        "view": a.view,
        "model": a.model,
        "backbone": a.backbone or "default",
        "input_size": list(size),
        "train_images": n_train,
        "coreset_sampling_ratio": ratio,
        # Where the PASS/FAIL threshold was fitted, and where these metrics come from.
        "threshold_fitted_on": CALIBRATION,
        # Metric values come back as tensors; round them to plain floats for JSON.
        "metrics_split": CALIBRATION,
        "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
        "onnx": str(onnx_path),
    }
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
