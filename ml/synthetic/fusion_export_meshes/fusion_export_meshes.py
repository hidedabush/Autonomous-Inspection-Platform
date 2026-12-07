"""Fusion API script: export every nut CAD file in data/Nut_dataset/ to an STL mesh.

Run it inside Autodesk Fusion (Utilities > Scripts and Add-ins > + > pick this folder > Run);
see ml/synthetic/README.md. It cannot run in plain Python because it needs Fusion's `adsk`
modules.

Fusion's API can import .f3d files but not .f3z archives (the import fails with
"InternalValidationError : bRet"), so the script works in two ways:
  - Open tabs: any design already open in Fusion whose name matches a CAD file (for example the
    tab "AIP.cracked.nut v1" for AIP.cracked.nut.f3z) is exported as it is and left open. This is
    how the .f3z files get exported: open them by hand first (File > Open > Open from my
    computer).
  - Import: a .f3d file with no matching open tab is opened in a new tab, exported, and closed
    without saving.
A .f3z with no matching open tab is listed in the summary as "open it first".

Each export is the whole design (root component, every visible body) as one binary STL in
data/Nut_dataset/meshes/<file name without extension>.stl, in millimetres. Fusion's own origin
is kept, so the six nuts share one coordinate frame and line up in the render scene. The bounding
box, body count and units of every mesh go into export_info.json beside the STLs.
"""

from __future__ import annotations

import json
import os
import re
import traceback

import adsk.core
import adsk.fusion

# Fine mesh, so the modelled threads survive the export. "High" is Fusion's finest preset; if the
# thread ridges still look faceted in the renders, switch to MeshRefinementCustom and set
# opts.surfaceDeviation (in cm, Fusion's internal unit) below.
REFINEMENT = adsk.fusion.MeshRefinementSettings.MeshRefinementHigh

CAD_EXTENSIONS = (".f3d", ".f3z")

# Fusion's API always works in centimetres internally, whatever units the design displays.
CM_TO_MM = 10.0

# Tab names can carry a version suffix ("AIP.cracked.nut v1"); file names don't.
VERSION_SUFFIX = re.compile(r"\s+v\d+$")


def default_source_dir() -> str:
    """data/Nut_dataset, found from this script's place in the repo (ml/synthetic/<script>/)."""
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.normpath(os.path.join(here, "..", "..", ".."))
    return os.path.join(repo, "data", "Nut_dataset")


def pick_source_dir(ui: adsk.core.UserInterface) -> str | None:
    """Use data/Nut_dataset if it exists; otherwise ask for the folder."""
    src = default_source_dir()
    if os.path.isdir(src):
        return src
    dlg = ui.createFolderDialog()
    dlg.title = "Select the folder with the nut CAD files (.f3d / .f3z)"
    if dlg.showDialog() != adsk.core.DialogResults.DialogOK:
        return None
    return dlg.folder


def bbox_mm(box: adsk.core.BoundingBox3D) -> dict:
    """Bounding box as min / max / size in millimetres."""
    lo = [box.minPoint.x, box.minPoint.y, box.minPoint.z]
    hi = [box.maxPoint.x, box.maxPoint.y, box.maxPoint.z]
    return {
        "min_mm": [round(v * CM_TO_MM, 4) for v in lo],
        "max_mm": [round(v * CM_TO_MM, 4) for v in hi],
        "size_mm": [round((h - l) * CM_TO_MM, 4) for l, h in zip(lo, hi)],
    }


def count_bodies(root: adsk.fusion.Component) -> dict:
    """Visible and hidden solid bodies in the root and all sub-components.

    More than one visible body usually means a leftover tool body or a duplicate, which would be
    exported into the STL too, so the summary flags it.
    """
    bodies = list(root.bRepBodies)
    for occ in root.allOccurrences:
        bodies.extend(occ.bRepBodies)
    visible = sum(1 for b in bodies if b.isVisible)
    return {"visible": visible, "hidden": len(bodies) - visible}


def design_of(doc: adsk.core.Document) -> adsk.fusion.Design | None:
    """The design inside a document, or None for documents that aren't designs (drawings)."""
    product = doc.products.itemByProductType("DesignProductType")
    return adsk.fusion.Design.cast(product) if product else None


def export_design(design: adsk.fusion.Design, name: str, out_dir: str) -> dict:
    """Export one design to <out_dir>/<name>.stl and return its record for export_info.json."""
    root = design.rootComponent
    stl_path = os.path.join(out_dir, name + ".stl")
    em = design.exportManager
    opts = em.createSTLExportOptions(root, stl_path)
    opts.meshRefinement = REFINEMENT
    opts.isBinaryFormat = True
    opts.isOneFilePerBody = False
    if not em.execute(opts):
        raise RuntimeError("Fusion reported that the STL export failed")
    return {
        "stl": os.path.basename(stl_path),
        "display_units": design.unitsManager.defaultLengthUnits,
        "bodies": count_bodies(root),
        "bbox": bbox_mm(root.boundingBox),
        "stl_bytes": os.path.getsize(stl_path),
    }


def open_designs(app: adsk.core.Application) -> dict[str, adsk.fusion.Design]:
    """Open design tabs by name, version suffix removed and lower-cased for matching."""
    found = {}
    for doc in app.documents:
        design = design_of(doc)
        if design:
            found[VERSION_SUFFIX.sub("", doc.name).lower()] = design
    return found


def import_and_export(
    app: adsk.core.Application, path: str, name: str, out_dir: str
) -> dict:
    """Open a .f3d in a new tab, export it, and close the tab without saving."""
    options = app.importManager.createFusionArchiveImportOptions(path)
    doc = app.importManager.importToNewDocument(options)
    try:
        design = design_of(doc)
        if not design:
            raise RuntimeError("the file has no design in it")
        return export_design(design, name, out_dir)
    finally:
        # Close without saving: the export must never change the source CAD.
        doc.close(False)


def run(context):
    app = adsk.core.Application.get()
    ui = app.userInterface
    try:
        src = pick_source_dir(ui)
        if not src:
            return
        files = sorted(f for f in os.listdir(src) if f.lower().endswith(CAD_EXTENSIONS))
        if not files:
            ui.messageBox(f"No .f3d or .f3z files found in:\n{src}")
            return

        out_dir = os.path.join(src, "meshes")
        os.makedirs(out_dir, exist_ok=True)
        tabs = open_designs(app)

        records, errors, need_open = [], [], []
        for f in files:
            name, ext = os.path.splitext(f)
            try:
                if name.lower() in tabs:
                    rec = export_design(tabs[name.lower()], name, out_dir)
                    rec["how"] = "open tab"
                elif ext.lower() == ".f3d":
                    rec = import_and_export(app, os.path.join(src, f), name, out_dir)
                    rec["how"] = "imported"
                else:
                    need_open.append(f)
                    continue
                rec["source"] = f
                records.append(rec)
            # Fusion API failures arrive as RuntimeError, file problems as OSError. Keep going
            # and report every failed file at the end.
            except (RuntimeError, OSError) as exc:
                errors.append(f"{f}: {exc}")

        info = {
            "refinement": "high",
            "units": "STL coordinates and bbox values are in millimetres",
            "meshes": records,
            "not_open": need_open,
            "errors": errors,
        }
        with open(os.path.join(out_dir, "export_info.json"), "w") as fh:
            json.dump(info, fh, indent=2)

        lines = [f"Exported {len(records)} of {len(files)} files to:\n{out_dir}\n"]
        for r in records:
            s = r["bbox"]["size_mm"]
            flag = "" if r["bodies"]["visible"] == 1 else "   <- check bodies"
            lines.append(
                f"{r['stl']}: {s[0]:.2f} x {s[1]:.2f} x {s[2]:.2f} mm, "
                f"{r['bodies']['visible']} visible body(ies), {r['how']}{flag}"
            )
        if need_open:
            lines.append(
                "\nOpen these in Fusion first (File > Open > Open from my computer), "
                "then run again:\n" + "\n".join(need_open)
            )
        if errors:
            lines.append("\nFailed:\n" + "\n".join(errors))
        ui.messageBox("\n".join(lines), "Nut mesh export")
    # Fusion hides uncaught script errors, so any error must end in a visible message box.
    except Exception:  # noqa: BLE001
        ui.messageBox("Failed:\n" + traceback.format_exc())
