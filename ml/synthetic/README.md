# Synthetic nut data

Turns the Fusion CAD of our nut into labelled training images. Why and what was decided:
`docs/adr/0002-synthetic-nut-data-from-cad.md`. Progress: `docs/devlog/2026-12-07-nut-synthetic-data.txt`.

```
data/Nut_dataset/*.f3d|.f3z --(1) Fusion script--> data/Nut_dataset/meshes/*.stl
                            --(2) BlenderProc----> data/aip_synth_v0.2/{top,side}/...
```

All of `data/` is git-ignored; the CAD, meshes and renders are kept in Google Drive (see `data/README.md`).

## 0. One-time setup for rendering (WSL)

In the training environment (`source ~/venvs/aip-ml/bin/activate`):

```bash
pip install blenderproc                   # or: uv pip install blenderproc
sudo apt install -y libsm6 libice6        # libraries Blender needs that Ubuntu doesn't ship by default
```

The first `blenderproc run` downloads Blender 4.2.1 into `~/blender/`, a few hundred MB.

- **Render on CUDA, not OptiX.** In WSL Blender sees the RTX 4060 as a CUDA device only. Asking
  for OptiX makes it quietly fall back to the CPU, which is about 3× slower.
- **`import blenderproc as bproc` must be the very first line** of any script run with
  `blenderproc run`, before even a docstring; BlenderProc refuses to run the script otherwise.

## 1. Export the CAD to STL (inside Fusion)

Input: the six files in `data/Nut_dataset/`: `AIP.Ideal.nut1.f3d` and the `.f3z` defect versions
(cracked, cut, fold, missinghole, missingthread). Their threads are modelled geometry, which the
"missing thread" defect depends on.

1. Open Autodesk Fusion.
2. **Utilities → Scripts and Add-ins** (or press Shift+S).
3. Click **+** next to the search box → **Script or add-in from device**, and select the folder
   `ml/synthetic/fusion_export_meshes` in this repo. Fusion needs the folder, not the .py file.
4. Select **fusion_export_meshes** in the list and click **Run**.

The script finds `data/Nut_dataset` from its own location in the repo; if the folder is missing
it asks for it.

**The .f3z files must be open first.** Fusion's API can import `.f3d` but not `.f3z` archives
(the import fails with "InternalValidationError : bRet"). So before running:

1. **File → Open → Open from my computer…** and open each `.f3z` (cracked, cut, fold,
   missinghole, missingthread). Fusion uploads each one to your cloud project and opens a tab.
2. Leave the tabs open and run the script.

Open tabs whose names match a CAD file are exported as they are and left open. A `.f3d` with no
open tab is opened in a new tab, exported, and closed **without saving**, so the source files are
never changed. A `.f3z` that isn't open is listed as "open it first".

Output in `data/Nut_dataset/meshes/`:

| File | Contents |
| --- | --- |
| `AIP.Ideal.nut1.stl`, `AIP.cracked.nut.stl`, ... | One binary STL per CAD file, high mesh refinement, Fusion's origin kept so all six line up |
| `export_info.json` | Per file: bounding box in mm, visible/hidden body count, display units, STL size, plus any errors |

When it finishes, a message lists each mesh's size in mm. Check that:

- all six files exported (no "Failed" section),
- the sizes match the nut's real dimensions, and the defect versions are the same size as the
  ideal one unless the defect removes material at the outside,
- each file has **1 visible body**. "check bodies" means extra bodies, such as a leftover cutting
  tool, were exported too: hide them in that file and run the script again.

## 2. Render the dataset (WSL)

From the repo root (`aip/`), in the training environment:

```bash
# Quick look first: 2 poses per class and split into a scratch folder (~12 min)
blenderproc run ml/synthetic/render_nut.py --config ml/configs/nut_synth_v0.2.yaml --limit 2 --out /tmp/nut_preview
#   add --splits calibration test_stress to preview only some splits

# Full set: 1,410 poses, 4,230 images (~6.5 h on an RTX 4060 laptop, ~17 s per pose)
mkdir -p data/aip_synth_v0.2
blenderproc run ml/synthetic/render_nut.py --config ml/configs/nut_synth_v0.2.yaml > data/aip_synth_v0.2/render.log 2>&1
```

Every setting is in `ml/configs/nut_synth_v0.2.yaml`, with comments saying which value is a
placeholder until the station exists. Each **pose** is one nut placed on the fixture with a
random yaw, offset and zinc finish, and the three station cameras render it together: top,
side `a` and side `b` (180° apart, tilted 25° down).

**Lighting (ADR-0002 D29, D34, D35):** a diffused ring light around each camera lens, all three
on for every image, plus a low-angle ring around the fixture that lights the hex flats. Each
light's brightness varies ±10% per pose.

**Splits (D28):** `train` (good only), `calibration` (sets the PASS/FAIL threshold; every tuning
choice is made on it), and the **locked** tests `test_fresh` (same conditions) and `test_stress`
(wider conditions: brighter/dimmer and tinted light, small camera offsets, zinc and fixture shade
outside the training range, defocus blur and sensor noise). Each split has its own seed. The
locked tests are graded once, at the end, with `verify_onnx.py --final`.

**Defect masks:** for each defect pose the script also renders depth twice, once with the
defect nut and once with the ideal nut in the same pose. Pixels whose depth differs by more than
0.02 mm form the mask. If a camera sees fewer than 20 such pixels, the defect is hidden in that
view and the image goes to `hidden/`, so it isn't scored as a visible defect.

Output in `data/aip_synth_v0.2/`:

| Path | Contents |
| --- | --- |
| `top/`, `side/` | One dataset per model (ADR-0002 D6): `<split>/good`, `<split>/<defect>`, `ground_truth/<split>/<defect>/*_mask.png`, `hidden/<split>/<defect>` and `hidden_masks/<split>/<defect>` |
| `labels.csv` | Every image: pose id, split, class, view, camera, path, defect visible, mask pixels |
| `meta/<pose>.json` | Each pose's random parameters (stress offsets, blur and noise included), so any image can be reproduced |
| `contact_<view>_<split>.png` | First images of each class, masks outlined in red: check these first |
| `render_info.json` | Config copy, Blender and BlenderProc versions, counts |

File names share the pose id across cameras (`000240.png` top, `000240_a.png` and `000240_b.png`
side), so the three images of one nut can be combined into one verdict. Pose ids are unique over
all splits and don't change with `--limit` or `--splits`. An interrupted run can be restarted
with the same command: poses that already have `meta/<pose>.json` are skipped.

The v0.1 set (random lights, train/test only, `nut_synth_v0.1.yaml`) was rendered by the version
of `render_nut.py` in commit 22602bc.
