import blenderproc as bproc  # noqa: I001  (BlenderProc requires this to be the very first line)

# Render the synthetic nut dataset from the exported CAD meshes.
#
# Run from the repo root (aip/) in the WSL training environment:
#   blenderproc run ml/synthetic/render_nut.py --config ml/configs/nut_synth_v0.2.yaml
#   ... --limit 2 --out /tmp/nut_preview      quick preview: 2 poses per class and split
#
# Each "pose" is one placement of one nut (ideal or defective) on the fixture: a random yaw and
# small offset and a random zinc finish. Every pose is rendered by the three station cameras at
# once: top, side "a" and side "b" (ADR-0002, D5/D22). Each camera has a diffused ring light
# around its lens, and all three rings are on for every image (D29, D34).
#
# The poses are grouped in splits (D28): train, calibration, test_fresh and test_stress. Each split
# has its own seed. test_stress widens the conditions beyond training (D33): ring brightness and
# tint, camera aim and position, zinc and fixture shade, plus defocus blur and sensor noise
# added after rendering. Every random value goes into meta/<pose id>.json.
#
# For defect poses the script also renders the depth of the same pose twice, once with the defect
# nut and once with the ideal nut, and marks the pixels whose depth differs. That mask (D21) shows
# where the defect is and whether it is visible at all in that camera; images where it isn't go
# to hidden/ instead, so they aren't scored as visible defects. (Depth only: BlenderProc's normals
# output came back empty in this scene, and depth alone already finds the 1-2 px crack.)
#
# Output (out_dir from the config), per view (top/, side/):
#   <view>/<split>/<class>/<image>.png             top: 000123.png, side: 000123_a.png, _b.png
#   <view>/ground_truth/<split>/<defect>/<image>_mask.png
#   <view>/hidden/<split>/<defect>/...             defect not visible from this camera
#   <view>/hidden_masks/<split>/<defect>/...
#   meta/<pose id>.json      one record per pose: its parameters and, per image, the mask size
#   labels.csv               every image: pose, split, class, view, camera, path, defect visible
#   render_info.json         config copy, versions, counts
#   contact_<view>_<split>.png   a grid of the first images per class, for a visual check
#
# A pose whose meta/<pose id>.json exists is skipped, so an interrupted run can be restarted.
# The v0.1 version of this script (random lights, train/test only) is in git at 22602bc.

import argparse
import csv
import json
import math
import time
from pathlib import Path

import bmesh
import bpy
import cv2
import mathutils
import numpy as np
import yaml

VIEWS = ("top", "side")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="Override out_dir from the config")
    ap.add_argument(
        "--limit",
        type=int,
        help="Render only this many poses per class and split (preview)",
    )
    ap.add_argument(
        "--splits", nargs="+", help="Render only these splits (default: all)"
    )
    return ap.parse_args()


# ------------------------------------------------------------------------------------------------
# The list of poses to render
# ------------------------------------------------------------------------------------------------


def make_jobs(cfg: dict, limit: int | None, only: list[str] | None) -> list[dict]:
    """Every pose as (pose id, split, class, mesh). Ids are unique over the whole dataset and
    don't depend on --limit or --splits, so a preview pose is the same pose in the full set."""
    jobs, pose_id = [], 0
    for split, s in cfg["splits"].items():
        groups = [("good", cfg["ideal_mesh"], s["good"])]
        groups += [(c, m, s["per_defect"]) for c, m in cfg["defects"].items()]
        for cls, mesh, n in groups:
            for i in range(n):
                if (limit is None or i < limit) and (only is None or split in only):
                    jobs.append(
                        {"pose_id": pose_id, "split": split, "cls": cls, "mesh": mesh}
                    )
                pose_id += 1
    return jobs


# ------------------------------------------------------------------------------------------------
# Scene set-up (once)
# ------------------------------------------------------------------------------------------------


def load_mesh(path: Path, cfg: dict) -> bproc.types.MeshObject:
    """Load an STL, weld its vertices so smooth shading works, and convert mm/Y-up to m/Z-up."""
    obj = bproc.loader.load_obj(str(path))[0]
    # STL stores every triangle separately; welding shared corners lets Blender smooth across
    # them. 1e-4 is in mesh units (mm), far below any real feature.
    bm = bmesh.new()
    bm.from_mesh(obj.blender_obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    bm.to_mesh(obj.blender_obj.data)
    bm.free()
    obj.set_shading_mode("auto", cfg["mesh"]["smooth_angle_deg"])
    obj.set_scale([cfg["mesh"]["units_to_m"]] * 3)
    obj.hide(True)
    return obj


def nut_thickness_m(obj: bproc.types.MeshObject, cfg: dict) -> float:
    """Height of the nut along the CAD up axis, in metres."""
    axis = "XYZ".index(cfg["mesh"]["up_axis"])
    v = np.array([vert.co[axis] for vert in obj.blender_obj.data.vertices])
    return float(v.max() - v.min()) * cfg["mesh"]["units_to_m"]


def look_at(loc: np.ndarray, target: np.ndarray, world_up) -> np.ndarray:
    """Camera rotation looking from loc at target with the image's up as close to world_up as
    possible. Blender cameras look along their local -Z with +Y up in the image."""
    f = target - loc
    f = f / np.linalg.norm(f)
    r = np.cross(f, world_up)
    r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    return np.column_stack([r, u, -f])


def set_intrinsics(cfg: dict) -> None:
    cam = cfg["cameras"]
    res = cfg["render"]["resolution"]
    fov = 2 * math.atan(cam["frame_mm"] / 2 / cam["distance_mm"])
    bproc.camera.set_resolution(res, res)
    bproc.camera.set_intrinsics_from_blender_params(
        lens=fov, lens_unit="FOV", clip_start=0.005, clip_end=2.0
    )


def nominal_cameras(cfg: dict, nut_mid_z: float) -> list[dict]:
    """The three station cameras: view, camera name, location, the point it aims at, and the
    world direction that should be up in its image."""
    cam = cfg["cameras"]
    dist = cam["distance_mm"] / 1000
    target = np.array([0.0, 0.0, nut_mid_z])
    # Top camera straight above the nut centre.
    cams = [
        {
            "view": "top",
            "camera": "top",
            "loc": target + [0, 0, dist],
            "target": target,
            "up": [0, 1, 0],
        }
    ]
    # Side cameras on a circle around the nut, tilted down, the fixture at the bottom of the image
    # for both (world Z up; asking BlenderProc for a forward vector left camera b upside down).
    elev = math.radians(cam["side"]["elevation_deg"])
    for name, az_deg in cam["side"]["azimuths_deg"].items():
        az = math.radians(az_deg)
        offset = dist * np.array(
            [
                math.cos(elev) * math.sin(az),
                -math.cos(elev) * math.cos(az),
                math.sin(elev),
            ]
        )
        cams.append(
            {
                "view": "side",
                "camera": name,
                "loc": target + offset,
                "target": target,
                "up": [0, 0, 1],
            }
        )
    return cams


def make_ring(name: str, cfg: dict):
    """A flat annulus around the camera lens with an emission shader: a diffused LED ring light.
    Built in the camera's own XY plane, so giving it the camera's matrix mounts it on the lens.
    Returns the object and its emission node (strength and colour change per pose)."""
    r = cfg["ring_lights"]
    r_in, r_out = r["inner_diameter_mm"] / 2000, r["outer_diameter_mm"] / 2000
    n = 64
    bm = bmesh.new()
    inner, outer = [], []
    for i in range(n):
        a = 2 * math.pi * i / n
        inner.append(bm.verts.new((r_in * math.cos(a), r_in * math.sin(a), 0.0)))
        outer.append(bm.verts.new((r_out * math.cos(a), r_out * math.sin(a), 0.0)))
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((inner[i], outer[i], outer[j], inner[j]))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    emission = nodes.new("ShaderNodeEmission")
    output = nodes.new("ShaderNodeOutputMaterial")
    mat.node_tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    mesh.materials.append(mat)
    return obj, emission


def make_low_ring(name: str, cfg: dict):
    """A low-angle ring light around the fixture: a short upright band of emitters circling the
    nut just above the fixture, shining inward at the hex flats. Fixed to the fixture, so it
    doesn't move with the cameras. Returns the object and its emission node."""
    low = cfg["low_ring"]
    r = low["radius_mm"] / 1000
    z0, z1 = (z / 1000 for z in low["z_mm"])
    n = 96
    bm = bmesh.new()
    bottom = [
        bm.verts.new(
            (r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z0)
        )
        for i in range(n)
    ]
    top = [bm.verts.new((v.co.x, v.co.y, z1)) for v in bottom]
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((bottom[i], top[i], top[j], bottom[j]))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    emission = nodes.new("ShaderNodeEmission")
    output = nodes.new("ShaderNodeOutputMaterial")
    mat.node_tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    mesh.materials.append(mat)
    return obj, emission


def setup_scene(cfg: dict, meshes: dict, cams: list[dict]) -> dict:
    """Fixture plane, materials, one ring light per camera and, if configured, a low-angle ring
    around the fixture; each pose re-randomises them."""
    fixture = bproc.object.create_primitive("PLANE", scale=[0.1, 0.1, 1])
    fixture_mat = bproc.material.create("fixture")
    fixture.add_material(fixture_mat)

    zinc = bproc.material.create("zinc")
    zinc.set_principled_shader_value("Metallic", 1.0)
    for obj in meshes.values():
        obj.clear_materials()
        obj.add_material(zinc)

    rings = [make_ring(f"ring_{c['camera']}", cfg) for c in cams]
    low = make_low_ring("ring_low", cfg) if cfg.get("low_ring") else None
    return {"fixture_mat": fixture_mat, "zinc": zinc, "rings": rings, "low": low}


# ------------------------------------------------------------------------------------------------
# Per pose
# ------------------------------------------------------------------------------------------------


def uniform(rng: np.random.Generator, lo_hi) -> float:
    return float(rng.uniform(lo_hi[0], lo_hi[1]))


def randomise(cfg: dict, rng: np.random.Generator, scene: dict, stress: bool) -> dict:
    """Draw this pose's placement, finish and light brightness; apply the finish and lights.
    The draw order is fixed, so a pose's values depend only on its seed."""
    p = {
        "yaw_deg": uniform(rng, cfg["pose"]["yaw_deg"]),
        "offset_mm": [
            uniform(rng, [-1, 1]) * cfg["pose"]["xy_jitter_mm"] for _ in range(2)
        ],
    }

    m = cfg["stress"]["materials"] if stress else cfg["materials"]
    color = [
        uniform(rng, [lo, hi])
        for lo, hi in zip(m["zinc"]["base_color_min"], m["zinc"]["base_color_max"])
    ]
    p["zinc_color"] = color
    p["zinc_roughness"] = uniform(rng, m["zinc"]["roughness"])
    scene["zinc"].set_principled_shader_value("Base Color", color + [1.0])
    scene["zinc"].set_principled_shader_value("Roughness", p["zinc_roughness"])

    grey = uniform(rng, m["fixture"]["grey"])
    p["fixture_grey"] = grey
    p["fixture_roughness"] = uniform(rng, m["fixture"]["roughness"])
    scene["fixture_mat"].set_principled_shader_value(
        "Base Color", [grey, grey, grey, 1.0]
    )
    scene["fixture_mat"].set_principled_shader_value(
        "Roughness", p["fixture_roughness"]
    )

    R = cfg["ring_lights"]
    var = cfg["stress"]["ring_variation"] if stress else R["variation"]
    tint = uniform(rng, [-1, 1]) * cfg["stress"]["light_tint"] if stress else 0.0
    p["ring_tint"] = tint
    p["ring_strength"] = []
    for _, emission in scene["rings"]:
        s = R["strength"] * uniform(rng, [1 - var, 1 + var])
        emission.inputs["Strength"].default_value = s
        emission.inputs["Color"].default_value = (1 + tint, 1.0, 1 - tint, 1.0)
        p["ring_strength"].append(s)
    if scene["low"] is not None:
        s = cfg["low_ring"]["strength"] * uniform(rng, [1 - var, 1 + var])
        emission = scene["low"][1]
        emission.inputs["Strength"].default_value = s
        emission.inputs["Color"].default_value = (1 + tint, 1.0, 1 - tint, 1.0)
        p["low_ring_strength"] = s

    p["world_strength"] = uniform(rng, R["world_strength"])
    bproc.renderer.set_world_background([0.5, 0.5, 0.5], strength=p["world_strength"])
    return p


def place_cameras(
    cfg: dict, cams: list[dict], scene: dict, rng: np.random.Generator, stress: bool
) -> list:
    """Set this pose's camera poses (BlenderProc frames 0, 1, 2) and mount each ring light on its
    camera. Under stress each camera aims a little off the nut and sits a little off its spot."""
    bproc.utility.reset_keyframes()
    offsets = []
    for c, (ring, _) in zip(cams, scene["rings"]):
        loc, target = np.array(c["loc"], float), np.array(c["target"], float)
        shift_mm, aim_mm = [0.0] * 3, [0.0] * 3
        if stress:
            s = cfg["stress"]
            dist_mm = cfg["cameras"]["distance_mm"]
            aim = dist_mm * math.tan(math.radians(s["camera_tilt_deg"]))
            shift_mm = [uniform(rng, [-1, 1]) * s["camera_shift_mm"] for _ in range(3)]
            aim_mm = [uniform(rng, [-1, 1]) * aim for _ in range(3)]
            loc = loc + np.array(shift_mm) / 1000
            target = target + np.array(aim_mm) / 1000
        mat = bproc.math.build_transformation_mat(loc, look_at(loc, target, c["up"]))
        bproc.camera.add_camera_pose(mat)
        ring.matrix_world = mathutils.Matrix(mat.tolist())
        offsets.append({"camera": c["camera"], "shift_mm": shift_mm, "aim_mm": aim_mm})
    return offsets


def place(obj: bproc.types.MeshObject, cfg: dict, p: dict) -> None:
    """Stand the nut on the fixture (CAD up axis -> Blender Z) with this pose's yaw and offset."""
    tilt = math.pi / 2 if cfg["mesh"]["up_axis"] == "Y" else 0.0
    obj.set_rotation_euler([tilt, 0.0, math.radians(p["yaw_deg"])])
    ox, oy = p["offset_mm"]
    obj.set_location([ox / 1000, oy / 1000, 0.0])


def show_only(meshes: dict, name: str) -> None:
    for key, obj in meshes.items():
        obj.hide(key != name)


def depth_pass(cfg: dict) -> list:
    """Depth for every camera. Depth (not anti-aliased) is exact with one sample, so this pass
    is far cheaper than the colour render."""
    bproc.renderer.set_max_amount_of_samples(1)
    bproc.renderer.set_denoiser(None)
    data = bproc.renderer.render()
    bproc.renderer.set_max_amount_of_samples(cfg["render"]["samples"])
    bproc.renderer.set_denoiser("INTEL" if cfg["render"].get("denoise") else None)
    return data["depth"]


def defect_mask(cfg: dict, d_def, d_ideal) -> np.ndarray:
    """Pixels where the defect nut's surface is nearer or farther than the ideal nut's (D21).

    Measured in step 3: where both nuts have the same surface the depth matches exactly, so the
    threshold can sit far below the crack's 0.07-0.09 mm. No morphological clean-up: it would
    erase the crack, which is only 1-2 px wide.
    """
    diff = np.abs(np.asarray(d_def, np.float64) - np.asarray(d_ideal, np.float64))
    return (diff > cfg["mask"]["depth_mm"] / 1000).astype(np.uint8) * 255


def degrade(img: np.ndarray, cfg: dict, rng: np.random.Generator) -> tuple:
    """Stress only: slight defocus (Gaussian blur) then sensor noise, on the 8-bit RGB image."""
    s = cfg["stress"]
    blur = uniform(rng, s["blur_sigma_px"])
    noise = uniform(rng, s["noise_sigma"])
    out = cv2.GaussianBlur(img, (0, 0), blur).astype(np.float64)
    out += rng.normal(0.0, noise, out.shape)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), {
        "blur_sigma_px": blur,
        "noise_sigma": noise,
    }


def image_name(pose_id: int, view: str, camera: str) -> str:
    return f"{pose_id:06d}" if view == "top" else f"{pose_id:06d}_{camera}"


def render_pose(cfg, job, cams, meshes, scene, out: Path) -> dict:
    split = job["split"]
    seed = cfg["splits"][split]["seed"]
    stress = bool(cfg["splits"][split].get("stress"))
    rng = np.random.default_rng([seed, job["pose_id"]])
    p = randomise(cfg, rng, scene, stress)
    p["cameras"] = place_cameras(cfg, cams, scene, rng, stress)
    is_defect = job["cls"] != "good"
    shown = job["cls"] if is_defect else "good"

    for obj in meshes.values():
        place(obj, cfg, p)
    show_only(meshes, shown)
    colors = bproc.renderer.render()["colors"]

    masks = [None] * len(cams)
    if is_defect:
        d_def = depth_pass(cfg)
        show_only(meshes, "good")
        d_ideal = depth_pass(cfg)
        masks = [defect_mask(cfg, d_def[i], d_ideal[i]) for i in range(len(cams))]

    images = []
    for i, c in enumerate(cams):
        view, camera = c["view"], c["camera"]
        name = image_name(job["pose_id"], view, camera)
        rec = {"view": view, "camera": camera}
        img = np.asarray(colors[i], np.uint8)
        if stress:
            img, rec["degrade"] = degrade(img, cfg, rng)
        if is_defect:
            pixels = int(np.count_nonzero(masks[i]))
            visible = pixels >= cfg["mask"]["min_pixels"]
            if visible:
                folder = out / view / split / job["cls"]
                mask_dir = out / view / "ground_truth" / split / job["cls"]
            else:
                folder = out / view / "hidden" / split / job["cls"]
                mask_dir = out / view / "hidden_masks" / split / job["cls"]
            mask_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(mask_dir / f"{name}_mask.png"), masks[i])
            rec.update({"mask_pixels": pixels, "defect_visible": visible})
        else:
            folder = out / view / split / "good"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.png"
        cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        rec["path"] = str(path.relative_to(out))
        images.append(rec)

    return {**job, "seed": seed, "stress": stress, "params": p, "images": images}


# ------------------------------------------------------------------------------------------------
# Outputs that summarise the run
# ------------------------------------------------------------------------------------------------


def write_labels(out: Path) -> list[dict]:
    rows = []
    for meta in sorted((out / "meta").glob("*.json")):
        rec = json.loads(meta.read_text())
        for img in rec["images"]:
            rows.append(
                {
                    "pose_id": rec["pose_id"],
                    "split": rec["split"],
                    "class": rec["cls"],
                    "view": img["view"],
                    "camera": img["camera"],
                    "path": img["path"],
                    "defect_visible": img.get("defect_visible", ""),
                    "mask_pixels": img.get("mask_pixels", ""),
                }
            )
    with open(out / "labels.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def mask_path_for(out: Path, r: dict) -> Path | None:
    if r["class"] == "good":
        return None
    sub = "ground_truth" if r["defect_visible"] is True else "hidden_masks"
    stem = Path(r["path"]).stem
    return out / r["view"] / sub / r["split"] / r["class"] / f"{stem}_mask.png"


def contact_sheets(
    out: Path, rows: list[dict], per_class: int = 4, tile: int = 256
) -> None:
    """One grid per view and split: a row per class, its first images, masks outlined red."""
    for view in VIEWS:
        for split in sorted({r["split"] for r in rows}):
            sel = [r for r in rows if r["view"] == view and r["split"] == split]
            classes = sorted({r["class"] for r in sel}, key=lambda c: (c != "good", c))
            grid_rows = []
            for cls in classes:
                picks = [r for r in sel if r["class"] == cls][:per_class]
                tiles = []
                for r in picks:
                    img = cv2.resize(cv2.imread(str(out / r["path"])), (tile, tile))
                    mask_path = mask_path_for(out, r)
                    if mask_path is not None and mask_path.exists():
                        m = cv2.resize(cv2.imread(str(mask_path), 0), (tile, tile))
                        cnts, _ = cv2.findContours(
                            m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                        )
                        cv2.drawContours(img, cnts, -1, (0, 0, 255), 1)
                    hidden = r["defect_visible"] is False
                    label = cls + (" (hidden)" if hidden else "")
                    cv2.putText(
                        img,
                        label,
                        (6, 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 255),
                        1,
                    )
                    tiles.append(img)
                tiles += [np.zeros((tile, tile, 3), np.uint8)] * (
                    per_class - len(tiles)
                )
                grid_rows.append(np.hstack(tiles))
            cv2.imwrite(str(out / f"contact_{view}_{split}.png"), np.vstack(grid_rows))


# ------------------------------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    out = args.out or Path(cfg["out_dir"])
    (out / "meta").mkdir(parents=True, exist_ok=True)

    bproc.init()
    bproc.renderer.set_render_devices(desired_gpu_device_type=cfg["render"]["device"])
    bproc.renderer.set_max_amount_of_samples(cfg["render"]["samples"])
    bproc.renderer.enable_depth_output(activate_antialiasing=False)
    # Plain sRGB output like an industrial camera, not Blender's film-style tone mapping.
    bpy.context.scene.view_settings.view_transform = "Standard"
    bpy.context.scene.view_settings.exposure = cfg["render"].get("exposure", 0.0)
    # The denoiser costs ~10 s per render call; depth passes never use it (see depth_pass).
    bproc.renderer.set_denoiser("INTEL" if cfg["render"].get("denoise") else None)

    mesh_dir = Path(cfg["mesh_dir"])
    meshes = {"good": load_mesh(mesh_dir / cfg["ideal_mesh"], cfg)}
    for cls, name in cfg["defects"].items():
        meshes[cls] = load_mesh(mesh_dir / name, cfg)
    nut_mid_z = nut_thickness_m(meshes["good"], cfg) / 2

    set_intrinsics(cfg)
    cams = nominal_cameras(cfg, nut_mid_z)
    scene = setup_scene(cfg, meshes, cams)

    jobs = make_jobs(cfg, args.limit, args.splits)
    todo = [j for j in jobs if not (out / "meta" / f"{j['pose_id']:06d}.json").exists()]
    print(
        f"{len(jobs)} poses, {len(jobs) - len(todo)} already done, {len(todo)} to render"
    )
    t0 = time.time()
    for k, job in enumerate(todo, 1):
        rec = render_pose(cfg, job, cams, meshes, scene, out)
        (out / "meta" / f"{job['pose_id']:06d}.json").write_text(
            json.dumps(rec, indent=1)
        )
        rate = (time.time() - t0) / k
        print(
            f"[{k}/{len(todo)}] pose {job['pose_id']} {job['split']}/{job['cls']} "
            f"{rate:.1f} s/pose, ~{rate * (len(todo) - k) / 60:.0f} min left",
            flush=True,
        )

    rows = write_labels(out)
    contact_sheets(out, rows)
    info = {
        "config": cfg,
        "config_file": str(args.config),
        "limit": args.limit,
        "splits": args.splits,
        "blender": bpy.app.version_string,
        "blenderproc": getattr(bproc, "__version__", "unknown"),
        "poses": len(jobs),
        "images": len(rows),
    }
    (out / "render_info.json").write_text(json.dumps(info, indent=2))
    print(f"Done: {len(rows)} images in {out}")


main()
