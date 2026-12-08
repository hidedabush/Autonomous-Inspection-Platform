import blenderproc as bproc  # noqa: I001  (BlenderProc requires this to be the very first line)

# Render the synthetic nut dataset from the exported CAD meshes.
#
# Run from the repo root (aip/) in the WSL training environment:
#   blenderproc run ml/synthetic/render_nut.py --config ml/configs/nut_synth_v0.1.yaml
#   ... --limit 2 --out /tmp/nut_preview      quick preview: 2 poses per class
#
# Each "pose" is one placement of one nut (ideal or defective) on the fixture: a random yaw and
# small offset, a random zinc finish, random lights. Every pose is rendered by the three station
# cameras at once: top, side "a" and side "b" (ADR-0002, D5/D22).
#
# For defect poses the script also renders the depth of the same pose twice, once with the defect
# nut and once with the ideal nut, and marks the pixels whose depth differs. That mask (D21) shows
# where the defect is and whether it is visible at all in that camera; images where it isn't go
# to hidden/ instead of test/, so they aren't scored as visible defects. (Depth only: BlenderProc's
# normals output came back empty in this scene, and depth alone already finds the 1-2 px crack.)
#
# Output (out_dir from the config):
#   top/train/good/000000.png                    side/train/good/000000_a.png, 000000_b.png
#   top/test/good/...                            side/test/good/...
#   top/test/<defect>/000240.png                 side/test/<defect>/000240_a.png
#   top/ground_truth/<defect>/000240_mask.png    side/ground_truth/<defect>/000240_a_mask.png
#   top/hidden/<defect>/...                      side/hidden/<defect>/...
#   meta/<pose id>.json      one record per pose: its parameters and, per image, the mask size
#   labels.csv               every image: pose, split, class, view, camera, path, defect visible
#   render_info.json         config copy, versions, counts
#   contact_<view>.png       a grid of the first images per class, for a visual check
#
# A pose whose meta/<pose id>.json exists is skipped, so an interrupted run can be restarted.

import argparse
import csv
import json
import math
import time
from pathlib import Path

import bmesh
import bpy
import cv2
import numpy as np
import yaml

VIEWS = ("top", "side")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="Override out_dir from the config")
    ap.add_argument(
        "--limit", type=int, help="Render only this many poses per class (preview)"
    )
    return ap.parse_args()


# ------------------------------------------------------------------------------------------------
# The list of poses to render
# ------------------------------------------------------------------------------------------------


def make_jobs(cfg: dict, limit: int | None) -> list[dict]:
    """Every pose as (pose id, split, class, mesh). Ids are unique over the whole dataset."""
    c = cfg["counts"]
    groups = [("train", "good", cfg["ideal_mesh"], c["train_good"])]
    groups.append(("test", "good", cfg["ideal_mesh"], c["test_good"]))
    for cls, mesh in cfg["defects"].items():
        groups.append(("test", cls, mesh, c["test_per_defect"]))

    jobs, pose_id = [], 0
    for split, cls, mesh, n in groups:
        for i in range(n):
            if limit is None or i < limit:
                jobs.append(
                    {"pose_id": pose_id, "split": split, "cls": cls, "mesh": mesh}
                )
            pose_id += 1  # ids stay the same with or without --limit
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


def setup_cameras(cfg: dict, nut_mid_z: float) -> list[tuple[str, str]]:
    """Add the three camera poses (BlenderProc frames 0, 1, 2) and return (view, camera) for each."""
    cam = cfg["cameras"]
    res = cfg["render"]["resolution"]
    dist = cam["distance_mm"] / 1000
    fov = 2 * math.atan(cam["frame_mm"] / 2 / cam["distance_mm"])
    bproc.camera.set_resolution(res, res)
    bproc.camera.set_intrinsics_from_blender_params(
        lens=fov, lens_unit="FOV", clip_start=0.005, clip_end=2.0
    )

    target = np.array([0.0, 0.0, nut_mid_z])
    frames = []
    # Top camera straight above the nut centre.
    loc = target + [0, 0, dist]
    rot = look_at(loc, target, world_up=[0, 1, 0])
    bproc.camera.add_camera_pose(bproc.math.build_transformation_mat(loc, rot))
    frames.append(("top", "top"))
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
        loc = target + offset
        rot = look_at(loc, target, world_up=[0, 0, 1])
        bproc.camera.add_camera_pose(bproc.math.build_transformation_mat(loc, rot))
        frames.append(("side", name))
    return frames


def setup_scene(cfg: dict, meshes: dict) -> dict:
    """Fixture plane, materials and lights that each pose then re-randomises."""
    fixture = bproc.object.create_primitive("PLANE", scale=[0.1, 0.1, 1])
    fixture_mat = bproc.material.create("fixture")
    fixture.add_material(fixture_mat)

    zinc = bproc.material.create("zinc")
    zinc.set_principled_shader_value("Metallic", 1.0)
    for obj in meshes.values():
        obj.clear_materials()
        obj.add_material(zinc)

    lights = []
    for i in range(cfg["lights"]["count"][1]):
        light = bproc.types.Light(light_type="AREA", name=f"light_{i}")
        lights.append(light)
    return {"fixture_mat": fixture_mat, "zinc": zinc, "lights": lights}


# ------------------------------------------------------------------------------------------------
# Per pose
# ------------------------------------------------------------------------------------------------


def uniform(rng: np.random.Generator, lo_hi) -> float:
    return float(rng.uniform(lo_hi[0], lo_hi[1]))


def randomise(
    cfg: dict, rng: np.random.Generator, scene: dict, target_z: float
) -> dict:
    """Draw this pose's nut placement, finish and lighting; apply all but the placement."""
    p = {
        "yaw_deg": uniform(rng, cfg["pose"]["yaw_deg"]),
        "offset_mm": [
            uniform(rng, [-1, 1]) * cfg["pose"]["xy_jitter_mm"] for _ in range(2)
        ],
    }

    m = cfg["materials"]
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

    L = cfg["lights"]
    n_on = int(rng.integers(L["count"][0], L["count"][1] + 1))
    p["lights"] = []
    target = np.array([0.0, 0.0, target_z])
    for i, light in enumerate(scene["lights"]):
        if i >= n_on:
            light.set_energy(0.0)
            continue
        az = rng.uniform(0, 2 * math.pi)
        el = math.radians(uniform(rng, L["elevation_deg"]))
        d = uniform(rng, L["distance_mm"]) / 1000
        loc = target + d * np.array(
            [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]
        )
        size = uniform(rng, L["size_mm"]) / 1000
        power = uniform(rng, L["power_w"])
        light.set_location(loc)
        light.set_rotation_mat(bproc.camera.rotation_from_forward_vec(target - loc))
        light.blender_obj.data.size = size
        light.set_energy(power)
        p["lights"].append(
            {
                "location_mm": (loc * 1000).round(2).tolist(),
                "size_mm": size * 1000,
                "power_w": power,
            }
        )

    p["world_strength"] = uniform(rng, L["world_strength"])
    bproc.renderer.set_world_background([0.5, 0.5, 0.5], strength=p["world_strength"])
    return p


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


def image_name(pose_id: int, view: str, camera: str) -> str:
    return f"{pose_id:06d}" if view == "top" else f"{pose_id:06d}_{camera}"


def render_pose(cfg, job, frames, meshes, scene, nut_mid_z, out: Path) -> dict:
    seed = cfg["seeds"][job["split"]]
    rng = np.random.default_rng([seed, job["pose_id"]])
    p = randomise(cfg, rng, scene, nut_mid_z)
    is_defect = job["cls"] != "good"
    shown = job["cls"] if is_defect else "good"

    for obj in meshes.values():
        place(obj, cfg, p)
    show_only(meshes, shown)
    colors = bproc.renderer.render()["colors"]

    masks = [None] * len(frames)
    if is_defect:
        d_def = depth_pass(cfg)
        show_only(meshes, "good")
        d_ideal = depth_pass(cfg)
        masks = [defect_mask(cfg, d_def[i], d_ideal[i]) for i in range(len(frames))]

    images = []
    for i, (view, camera) in enumerate(frames):
        name = image_name(job["pose_id"], view, camera)
        rec = {"view": view, "camera": camera}
        if is_defect:
            pixels = int(np.count_nonzero(masks[i]))
            visible = pixels >= cfg["mask"]["min_pixels"]
            folder = out / view / ("test" if visible else "hidden") / job["cls"]
            mask_dir = (
                out
                / view
                / ("ground_truth" if visible else "hidden_masks")
                / job["cls"]
            )
            mask_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(mask_dir / f"{name}_mask.png"), masks[i])
            rec.update({"mask_pixels": pixels, "defect_visible": visible})
        else:
            folder = out / view / job["split"] / "good"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.png"
        cv2.imwrite(str(path), cv2.cvtColor(np.asarray(colors[i]), cv2.COLOR_RGB2BGR))
        rec["path"] = str(path.relative_to(out))
        images.append(rec)

    return {**job, "seed": seed, "params": p, "images": images}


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


def contact_sheets(
    out: Path, rows: list[dict], per_class: int = 4, tile: int = 256
) -> None:
    """One grid per view: a row per class, the first images of that class, masks outlined red."""
    for view in VIEWS:
        classes = sorted({r["class"] for r in rows}, key=lambda c: (c != "good", c))
        grid_rows = []
        for cls in classes:
            picks = [r for r in rows if r["view"] == view and r["class"] == cls][
                :per_class
            ]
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
                label = cls + ("" if r["defect_visible"] in ("", True) else " (hidden)")
                cv2.putText(
                    img, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1
                )
                tiles.append(img)
            tiles += [np.zeros((tile, tile, 3), np.uint8)] * (per_class - len(tiles))
            grid_rows.append(np.hstack(tiles))
        cv2.imwrite(str(out / f"contact_{view}.png"), np.vstack(grid_rows))


def mask_path_for(out: Path, r: dict) -> Path | None:
    if r["class"] == "good":
        return None
    p = Path(r["path"])
    sub = "ground_truth" if p.parts[1] == "test" else "hidden_masks"
    return out / p.parts[0] / sub / r["class"] / f"{p.stem}_mask.png"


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
    # The denoiser costs ~10 s per render call; depth passes never use it (see depth_pass).
    bproc.renderer.set_denoiser("INTEL" if cfg["render"].get("denoise") else None)

    mesh_dir = Path(cfg["mesh_dir"])
    meshes = {"good": load_mesh(mesh_dir / cfg["ideal_mesh"], cfg)}
    for cls, name in cfg["defects"].items():
        meshes[cls] = load_mesh(mesh_dir / name, cfg)
    nut_mid_z = nut_thickness_m(meshes["good"], cfg) / 2

    frames = setup_cameras(cfg, nut_mid_z)
    scene = setup_scene(cfg, meshes)

    jobs = make_jobs(cfg, args.limit)
    todo = [j for j in jobs if not (out / "meta" / f"{j['pose_id']:06d}.json").exists()]
    print(
        f"{len(jobs)} poses, {len(jobs) - len(todo)} already done, {len(todo)} to render"
    )
    t0 = time.time()
    for k, job in enumerate(todo, 1):
        rec = render_pose(cfg, job, frames, meshes, scene, nut_mid_z, out)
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
        "blender": bpy.app.version_string,
        "blenderproc": getattr(bproc, "__version__", "unknown"),
        "poses": len(jobs),
        "images": len(rows),
    }
    (out / "render_info.json").write_text(json.dumps(info, indent=2))
    print(f"Done: {len(rows)} images in {out}")


main()
