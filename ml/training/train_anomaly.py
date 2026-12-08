"""Train the nut anomaly-detection model for one camera view, evaluate it and export ONNX.

The station sees each nut with three cameras: top, side a and side b. There are two models: one
for the top view and one shared by both side cameras (docs/adr/0002-synthetic-nut-data-from-cad.md,
D5/D6). --view picks which one to train.

Data layout (written by ml/synthetic/render_nut.py, see ml/synthetic/README.md):
  <data-root>/<view>/train/good             good nuts, the only training data
  <data-root>/<view>/test/good              good nuts for evaluation
  <data-root>/<view>/test/<defect>          defects visible from this view
  <data-root>/<view>/ground_truth/<defect>  pixel masks of those defects
  <data-root>/<view>/hidden/...             defects this view can't see: not used here

The exported model contains anomalib's pre- and post-processing, so its input is an RGB image
scaled to 0-1 (NCHW float32) and its `pred_score` output is normalized so that 0.5 is the
PASS/FAIL threshold. See ml/export/README.md for the next steps (verify, TensorRT).

Examples, from the repo root:
  python ml/training/train_anomaly.py --view top
  python ml/training/train_anomaly.py --view side --backbone resnet18
"""

import argparse
import json
from pathlib import Path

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


def nut_datamodule(root: Path, view: str, workers: int) -> Folder:
    """anomalib's Folder datamodule over one view of the synthetic nut set."""
    cat = root / view
    defects = sorted(
        d.name for d in (cat / "test").iterdir() if d.is_dir() and d.name != "good"
    )
    if not defects:
        raise SystemExit(f"{cat / 'test'} has no defect folders besides good/")
    # Masks only if every defect type has them: anomalib pairs masks with images in sorted
    # path order, so a partial set would attach masks to the wrong images. Like the image
    # folders, they are given relative to root: anomalib joins them to root itself, so a path
    # that already starts with the data root would be doubled.
    mask_dirs = [f"ground_truth/{d}" for d in defects]
    masks = mask_dirs if all((cat / m).is_dir() for m in mask_dirs) else None
    return Folder(
        name=view,
        root=cat,
        normal_dir="train/good",
        normal_test_dir="test/good",
        abnormal_dir=[f"test/{d}" for d in defects],
        mask_dir=masks,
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
        default=Path("data/aip_synth_v0.1"),
        help="Synthetic nut dataset folder, the one holding top/ and side/",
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
    # Background processes that load images while the GPU works.
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    # Only pass a backbone when one was given, so each model keeps its own default otherwise.
    model_kwargs = {"backbone": a.backbone} if a.backbone else {}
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
    size = (a.image_size, a.image_size)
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
        # Metric values come back as tensors; round them to plain floats for JSON.
        "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
        "onnx": str(onnx_path),
    }
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
