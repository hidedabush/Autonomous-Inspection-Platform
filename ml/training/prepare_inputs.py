"""Shrink a rendered nut dataset to the model's input size, exactly the way the station does.

Why: the exported model resizes its input internally with torchvision (bilinear + antialias),
while the C++ station code (aip::to_model_input) and ml/export/verify_onnx.py shrink camera
frames with area averaging (cv2.INTER_AREA). The two give slightly different pixels, and on
v0.2 calibration that difference alone took good-nut false alarms from 1% to 61% (devlog step 9).
Training on images that are already shrunk with INTER_AREA to the model size makes the model's
own resize a no-op, so training, verification and the Jetson all see identical pixels.

What it writes, from <src> to <dst> (default: <src>_<size>, e.g. data/aip_synth_v0.2_256):
  - every image under <view>/<split>/<class>/ and <view>/hidden/..., optionally cropped to a
    square box first (--crop), then shrunk with cv2.INTER_AREA to --size x --size
  - masks under <view>/ground_truth/... and <view>/hidden_masks/..., shrunk the same way and
    re-thresholded to 0/255
  - labels.csv and render_info.json, copied (paths stay relative, so they still match)
  - side/train/good: by default one camera per pose (even pose ids camera a, odd ids b), so the
    shared side model trains on as many images as the top model instead of twice as many
    (--side-train all keeps both). The other splits keep both side cameras.

The crop box is per view, in source pixels: --crop top:X,Y,SIZE. Without it the whole frame is
used, which suits the renders (the nut fills most of the 1024 px frame). For the real 1080p
cameras the same box must be applied in C++ before aip::to_model_input.

Example, from the repo root:
  python ml/training/prepare_inputs.py --src data/aip_synth_v0.2 --size 256
"""

import argparse
import shutil
from pathlib import Path

import cv2

MASK_DIRS = ("ground_truth", "hidden_masks")


def parse_crops(values: list[str]) -> dict[str, tuple[int, int, int]]:
    crops = {}
    for v in values:
        view, box = v.split(":")
        x, y, size = (int(n) for n in box.split(","))
        crops[view] = (x, y, size)
    return crops


def shrink(img, size: int, crop: tuple[int, int, int] | None):
    """Crop (optional) then area-average down to size x size. Same as aip::to_model_input."""
    if crop:
        x, y, s = crop
        img = img[y : y + s, x : x + s]
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def keep_side_train(path: Path) -> bool:
    """One side camera per pose: even pose ids keep camera a, odd ids keep camera b."""
    pose, cam = path.stem.split("_")
    return (int(pose) % 2 == 0) == (cam == "a")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--src", type=Path, default=Path("data/aip_synth_v0.2"))
    ap.add_argument("--dst", type=Path, help="Default: <src>_<size>")
    ap.add_argument("--size", type=int, default=256, help="Square model input size")
    ap.add_argument(
        "--crop", action="append", default=[], help="VIEW:X,Y,SIZE crop box, repeatable"
    )
    ap.add_argument("--side-train", choices=["alternate", "all"], default="alternate")
    a = ap.parse_args()

    dst = a.dst or a.src.with_name(f"{a.src.name}_{a.size}")
    crops = parse_crops(a.crop)
    for name in ("labels.csv", "render_info.json"):
        if (a.src / name).exists():
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(a.src / name, dst / name)

    for view in ("top", "side"):
        files = sorted((a.src / view).rglob("*.png"))
        written = skipped = 0
        for i, src in enumerate(files, 1):
            rel = src.relative_to(a.src)
            if (
                view == "side"
                and a.side_train == "alternate"
                and rel.parts[1:4] == ("train", "good", src.name)
                and not keep_side_train(src)
            ):
                skipped += 1
                continue
            out = dst / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            is_mask = rel.parts[1] in MASK_DIRS
            img = cv2.imread(
                str(src), cv2.IMREAD_GRAYSCALE if is_mask else cv2.IMREAD_COLOR
            )
            small = shrink(img, a.size, crops.get(view))
            if is_mask:
                small = ((small > 127) * 255).astype("uint8")
            cv2.imwrite(str(out), small)
            written += 1
            if i % 200 == 0 or i == len(files):
                print(f"{view}: {i}/{len(files)} images", flush=True)
        print(
            f"{view}: wrote {written}, left out {skipped} side train images (one camera per pose)"
        )
    print(f"done: {dst}")


if __name__ == "__main__":
    main()
