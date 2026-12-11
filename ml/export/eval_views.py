"""Combine the three camera images of each synthetic nut into one PASS/FAIL verdict.

The station sees every nut with three cameras: top, side a and side b (ADR-0002 D5). The top
model scores the top image and the side model scores both side images. A nut FAILS if any of its
images scores 0.5 or more (D6). This script joins the scores written by
`verify_onnx.py --scores-csv --include-hidden` with the dataset's labels.csv and reports:

  - per camera: how often each defect is detected in the images where it is visible, and how
    often a good nut is wrongly failed;
  - per nut: the combined verdict, which is what the station would do;
  - how many defective nuts no camera can see at all (no model can catch those).

--split picks which split's nuts to judge (calibration by default). --engine picks the scores:
TensorRT (default, what the station runs; needs verify_onnx.py --tensorrt) or ONNX Runtime. The score CSVs must come
from verify_onnx.py run on that same split; a locked split's CSVs exist only after its --final run.

Example, from the repo root:
  python ml/export/eval_views.py --labels data/aip_synth_v0.2/labels.csv --split calibration \
      --scores ml/runs/patchcore-resnet18/aip_synth_v0.2/top/scores_calibration.csv \
               ml/runs/patchcore-resnet18/aip_synth_v0.2/side/scores_calibration.csv \
      --out-json ml/runs/patchcore-resnet18/aip_synth_v0.2/combined_calibration.json
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

THRESHOLD = 0.5  # same PASS/FAIL line as verify_onnx.py and the C++ classifier
CAMERAS = ("top", "a", "b")


def load_scores(paths: list[Path], column: str) -> dict[str, float]:
    scores = {}
    for p in paths:
        with open(p, newline="") as fh:
            for row in csv.DictReader(fh):
                if column not in row:
                    raise SystemExit(
                        f"{p} has no '{column}' column: run verify_onnx.py with --tensorrt"
                    )
                scores[row["path"]] = float(row[column])
    return scores


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument(
        "--scores", type=Path, nargs="+", required=True, help="Top and side CSVs"
    )
    ap.add_argument(
        "--split",
        choices=["calibration", "test_fresh", "test_stress"],
        default="calibration",
    )
    ap.add_argument(
        "--engine",
        choices=["onnx", "tensorrt"],
        default="tensorrt",
        help="Which runtime's scores to judge: TensorRT FP16 is what the station runs (D31)",
    )
    ap.add_argument("--out-json", type=Path)
    a = ap.parse_args()

    scores = load_scores(a.scores, "trt_score" if a.engine == "tensorrt" else "score")
    with open(a.labels, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == a.split]
    if not rows:
        raise SystemExit(f"labels.csv has no {a.split} images")

    # Every nut must have all three images scored, or the combined verdict is meaningless.
    missing = [r["path"] for r in rows if r["path"] not in scores]
    if missing:
        raise SystemExit(
            f"{len(missing)} {a.split} images have no score, e.g. {missing[0]}. Run "
            f"verify_onnx.py --split {a.split} with --scores-csv and --include-hidden for both "
            "top and side."
        )

    nuts: dict[int, dict] = defaultdict(lambda: {"images": {}})
    for r in rows:
        nut = nuts[int(r["pose_id"])]
        nut["class"] = r["class"]
        nut["images"][r["camera"]] = {
            "score": scores[r["path"]],
            # Good images have no visibility flag; for them "visible" doesn't apply.
            "visible": r["defect_visible"] != "False",
        }

    print(f"Split: {a.split}, {len(nuts)} nuts, {a.engine} scores\n")
    result = {"split": a.split, "engine": a.engine, "per_camera": {}, "per_nut": {}}
    classes = sorted(
        {n["class"] for n in nuts.values()}, key=lambda c: (c != "good", c)
    )

    print("Per camera (defects: only images where the defect is visible)")
    print(f"  {'class':14s}" + "".join(f"{c:>16s}" for c in CAMERAS))
    for cls in classes:
        cells, line = {}, f"  {cls:14s}"
        for cam in CAMERAS:
            imgs = [
                n["images"][cam]
                for n in nuts.values()
                if n["class"] == cls and n["images"][cam]["visible"]
            ]
            if not imgs:
                line += f"{'not visible':>16s}"
                continue
            rate = sum(i["score"] >= THRESHOLD for i in imgs) / len(imgs)
            cells[cam] = {"n": len(imgs), "fail_rate": round(rate, 4)}
            line += f"{rate:>10.1%} (n={len(imgs):2d})"
        result["per_camera"][cls] = cells
        print(line)
    print("  (good: share wrongly failed; defects: share detected)")

    print("\nPer nut: FAIL if any camera scores >= 0.5")
    print(f"  {'class':14s}{'nuts':>6s}{'result':>22s}{'seen by no camera':>20s}")
    total_ok = total = 0
    for cls in classes:
        group = [n for n in nuts.values() if n["class"] == cls]
        fails = [
            any(i["score"] >= THRESHOLD for i in n["images"].values()) for n in group
        ]
        unseen = sum(not any(i["visible"] for i in n["images"].values()) for n in group)
        if cls == "good":
            rate, what, ok = (
                sum(fails) / len(group),
                "wrongly failed",
                len(group) - sum(fails),
            )
        else:
            rate, what, ok = sum(fails) / len(group), "caught", sum(fails)
        total_ok += ok
        total += len(group)
        unseen_txt = "-" if cls == "good" else str(unseen)
        print(f"  {cls:14s}{len(group):6d}{rate:>8.1%} {what:13s}{unseen_txt:>20s}")
        result["per_nut"][cls] = {
            "nuts": len(group),
            "fail_rate": round(rate, 4),
            "not_visible_to_any_camera": None if cls == "good" else unseen,
        }
    result["nut_accuracy"] = round(total_ok / total, 4)
    print(
        f"\nNut-level accuracy (good passed + defective failed): {total_ok / total:.1%}"
    )

    if a.out_json:
        a.out_json.parent.mkdir(parents=True, exist_ok=True)
        a.out_json.write_text(json.dumps(result, indent=2))
        print(f"written {a.out_json}")


if __name__ == "__main__":
    main()
