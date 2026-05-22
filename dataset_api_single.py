"""
dataset_api.py
==============
Internal processing layer for the PhysX Mobility dataset.
Handles indexing, searching, and loading objects.
Not meant to be run directly — imported by select_object.py.
"""

import os
import json
import re
from pathlib import Path


# ---------------------------------------------------------------------------
# Index builder
# ---------------------------------------------------------------------------

def build_index(dataset_dir: str) -> list[dict]:
    """
    Scans the finaljson/ directory and builds a list of object records.
    Each record: { id, name, category, dimension, num_parts }
    """
    finaljson_dir = Path(dataset_dir) / "finaljson"
    if not finaljson_dir.exists():
        raise FileNotFoundError(f"finaljson directory not found at {finaljson_dir}")

    index = []
    for json_file in sorted(finaljson_dir.glob("*.json")):
        object_id = json_file.stem
        try:
            with open(json_file, "r") as f:
                data = json.load(f)
            index.append({
                "id":         object_id,
                "name":       data.get("object_name", "Unknown"),
                "category":   data.get("category", "Unknown"),
                "dimension":  data.get("dimension", "N/A"),
                "num_parts":  len(data.get("parts", [])),
            })
        except (json.JSONDecodeError, OSError):
            # Skip malformed files silently
            pass

    return index


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def search_by_name(index: list[dict], query: str) -> list[dict]:
    """
    Case-insensitive substring search across object name and category.
    Returns a list of matching records.
    """
    query_lower = query.lower().strip()
    return [
        rec for rec in index
        if query_lower in rec["name"].lower() or query_lower in rec["category"].lower()
    ]


def get_by_id(index: list[dict], object_id: str) -> dict | None:
    """Return the index record for the given object ID, or None if not found."""
    for rec in index:
        if rec["id"] == object_id:
            return rec
    return None


# ---------------------------------------------------------------------------
# Loader — wraps the main pipeline
# ---------------------------------------------------------------------------

def parse_density(density_str: str) -> float:
    """Convert density string like '1.1 g/cm^3' to kg/m^3."""
    try:
        val = float(density_str.split(" ")[0])
        return val * 1000.0 if "g/cm^3" in density_str else val
    except Exception:
        return 1000.0


def load_object_parts(dataset_dir: str, object_id: str) -> list[dict]:
    """
    Load all mesh parts for the given object ID.
    Returns list of { mesh, density, name } dicts ready for the pipeline.
    """
    import trimesh  # deferred import so dataset_api is importable without trimesh

    json_path = Path(dataset_dir) / "finaljson" / f"{object_id}.json"
    if not json_path.exists():
        raise FileNotFoundError(f"No JSON found for object {object_id} at {json_path}")

    with open(json_path, "r") as f:
        data = json.load(f)

    parts_list = []
    for part_info in data.get("parts", []):
        density = parse_density(part_info.get("density", "1.0 g/cm^3"))
        part_name = part_info.get("name", "unknown_part")

        for obj_name in part_info.get("obj", []):
            obj_path = (
                Path(dataset_dir) / "partseg" / str(object_id) / "objs" / f"{obj_name}.obj"
            )
            if not obj_path.exists():
                print(f"  [warn] Missing mesh: {obj_path.name}")
                continue

            mesh = trimesh.load(str(obj_path), force="mesh")
            if isinstance(mesh, trimesh.Scene):
                meshes = list(mesh.geometry.values())
                mesh = trimesh.util.concatenate(meshes) if meshes else None
            if mesh is None or len(mesh.vertices) == 0:
                continue

            parts_list.append({
                "mesh":    mesh,
                "density": density,
                "name":    f"{part_name}_{obj_name}",
            })

    return parts_list


def run_pipeline(dataset_dir: str, object_id: str, output_dir: str = ".") -> bool:
    """
    Full pipeline: load → kinematics → export raw PLY + torque PLY + areal mass heatmap.
    Returns True on success.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import trimesh
    import trimesh.visual

    print(f"\n  Loading object {object_id} ...")
    parts = load_object_parts(dataset_dir, object_id)
    if not parts:
        print("  Error: No parts loaded.")
        return False

    # --- Kinematics ---
    total_mass = 0.0
    com_num = np.zeros(3)
    for p in parts:
        mesh = p["mesh"]
        try:
            vol = mesh.convex_hull.volume
        except Exception:
            vol = abs(mesh.volume) if mesh.volume else 0.0
        mass = vol * p["density"]
        total_mass += mass
        com_num += mesh.centroid * mass

    global_com = com_num / total_mass if total_mass > 0 else np.zeros(3)
    print(f"  Total Mass : {total_mass:.4f} kg")
    print(f"  Center of Mass : {global_com}")

    # --- Export raw mesh ---
    raw_path = os.path.join(output_dir, f"{object_id}_raw.ply")
    combined_raw = trimesh.util.concatenate([p["mesh"] for p in parts])
    combined_raw.export(raw_path)
    print(f"  Exported raw mesh → {raw_path}")

    # --- Torque map ---
    g = np.array([0, 0, -9.81])
    weight = total_mass * g

    all_verts, all_faces, all_colors = [], [], []
    offset = 0
    cmap = plt.get_cmap("jet")

    for p in parts:
        mesh = p["mesh"]
        verts = mesh.vertices
        L_j = global_com - verts
        torques = np.cross(L_j, weight)
        mags = np.linalg.norm(torques, axis=1)
        rng = mags.max() - mags.min()
        norm = (mags - mags.min()) / rng if rng > 1e-6 else np.zeros_like(mags)
        colors = (cmap(norm)[:, :3] * 255).astype("uint8")

        all_verts.append(verts)
        all_faces.append(mesh.faces + offset)
        all_colors.append(colors)
        offset += len(verts)

    cv = np.vstack(all_verts)
    cf = np.vstack(all_faces)
    cc = np.vstack(all_colors)
    alpha = np.full((len(cc), 1), 255, dtype="uint8")

    torque_mesh = trimesh.Trimesh(vertices=cv, faces=cf, process=False)
    torque_mesh.visual = trimesh.visual.ColorVisuals(
        mesh=torque_mesh,
        vertex_colors=np.hstack([cc, alpha])
    )
    torque_path = os.path.join(output_dir, f"{object_id}_torque.ply")
    torque_mesh.export(torque_path)
    print(f"  Exported torque map → {torque_path}")

    # --- 2D Areal Mass Heatmap (ray-casting) ---
    # M_GT(u,v) = Sum( d_k * rho_k )   [kg/m^2]
# --- 2D Areal Mass Heatmap (ray-casting) ---
    import cv2
    resolution = (256, 256)
    areal_mass_map = np.zeros(resolution)

    # 1. Compute global bounding box to set up the Orthographic Grid
    all_verts = np.vstack([p["mesh"].vertices for p in parts])
    min_b = all_verts.min(axis=0)
    max_b = all_verts.max(axis=0)
    center = (max_b + min_b) / 2.0

    # Force a 1:1 physical aspect ratio to prevent stretching
    extent = max(max_b[0] - min_b[0], max_b[1] - min_b[1]) * 1.2

    # 2. Generate a grid of parallel downward rays (Top-Down / Orthographic)
    xs = np.linspace(center[0] - extent/2, center[0] + extent/2, resolution[1])
    ys = np.linspace(center[1] + extent/2, center[1] - extent/2, resolution[0])
    xx, yy = np.meshgrid(xs, ys)

    origins = np.c_[xx.ravel(), yy.ravel(), np.full(xx.size, max_b[2] + 1.0)]
    vectors = np.tile([0, 0, -1], (len(origins), 1))

    # 3. Raycast part by part
# 3. Raycast part by part
    for p in parts:
        mesh = p["mesh"]
        density = p["density"]

        # FIX 1: Raycast against the convex hull to match the mass calculation!
        try:
            target_mesh = mesh.convex_hull
            # Fallback if the hull is empty
            if target_mesh.is_empty:
                target_mesh = mesh
        except Exception:
            target_mesh = mesh

        try:
            intersector = trimesh.ray.ray_pyembree.RayMeshIntersector(target_mesh)
        except Exception:
            intersector = trimesh.ray.ray_triangle.RayMeshIntersector(target_mesh)

        locations, index_ray, _ = intersector.intersects_location(origins, vectors)

        ray_hits: dict[int, list] = {}
        for loc, ray_idx in zip(locations, index_ray):
            ray_hits.setdefault(int(ray_idx),[]).append(loc)

        for ray_idx, hits in ray_hits.items():
            dists = sorted([origins[ray_idx][2] - pt[2] for pt in hits])

            dedup_dists =[]
            for d in dists:
                if not dedup_dists or (d - dedup_dists[-1] > 1e-5):
                    dedup_dists.append(d)

            thickness = 0.0
            for i in range(0, len(dedup_dists) - 1, 2):
                thickness += (dedup_dists[i+1] - dedup_dists[i])

            row = ray_idx // resolution[1]
            col = ray_idx % resolution[1]
            areal_mass_map[row, col] += thickness * density

    # 4. Colorize and Export
    if areal_mass_map.max() > 0:
        normalized = cv2.normalize(areal_mass_map, None, 0, 255, cv2.NORM_MINMAX)
    else:
        normalized = np.zeros_like(areal_mass_map)

    heatmap_colored = cv2.applyColorMap(normalized.astype(np.uint8), cv2.COLORMAP_TURBO)
    
    # FIX 2: Nuke floating point noise to keep the background purely black
    heatmap_colored[areal_mass_map < 1e-4] = [0, 0, 0]

    heatmap_path = os.path.join(output_dir, f"{object_id}_areal_mass.png")
    cv2.imwrite(heatmap_path, heatmap_colored)
    print(f"  Exported areal mass heatmap → {heatmap_path}")
    
    return True