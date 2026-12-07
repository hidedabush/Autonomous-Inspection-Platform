# Synthetic nut data

Turns the Fusion CAD of our nut into labelled training images. Why and what was decided:
`docs/adr/0002-synthetic-nut-data-from-cad.md`. Progress: `docs/devlog/2026-12-07-nut-synthetic-data.txt`.

```
data/Nut_dataset/*.f3d|.f3z --(1) Fusion script--> data/Nut_dataset/meshes/*.stl
                            --(2) BlenderProc----> data/aip_synth_v0.1/{top,side}/...   (step 3, coming)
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
