"""
dataset_api.py
==============
Internal processing layer for the PhysX Mobility dataset.
Handles indexing, searching, and loading objects.
Not meant to be run directly — imported by select_object.py.
"""

import os
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Index builder
# ---------------------------------------------------------------------------

def build_index(dataset_dir: str) -> list[dict]:
    finaljson_dir = Path(dataset_dir) / "finaljson"
    if not finaljson_dir.exists():
        raise FileNotFoundError(f"finaljson directory not found at {finaljson_dir}")

    index =[]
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
                "num_parts":  len(data.get("parts",[])),
            })
        except (json.JSONDecodeError, OSError):
            pass

    return index

def search_by_name(index: list[dict], query: str) -> list[dict]:
    query_lower = query.lower().strip()
    return[
        rec for rec in index
        if query_lower in rec["name"].lower() or query_lower in rec["category"].lower()
    ]

def get_by_id(index: list[dict], object_id: str) -> dict | None:
    for rec in index:
        if rec["id"] == object_id:
            return rec
    return None

def parse_density(density_str: str) -> float:
    try:
        val = float(density_str.split(" ")[0])
        return val * 1000.0 if "g/cm^3" in density_str else val
    except Exception:
        return 1000.0

def load_object_parts(dataset_dir: str, object_id: str) -> list[dict]:
    import trimesh

    json_path = Path(dataset_dir) / "finaljson" / f"{object_id}.json"
    with open(json_path, "r") as f:
        data = json.load(f)

    # Global texture atlas fallback
    global_texture = None
    img_dir = Path(dataset_dir) / "partseg" / str(object_id) / "images"
    possible_imgs = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
    if possible_imgs:
        try:
            global_texture = np.array(Image.open(possible_imgs[0]).convert('RGB'))
        except Exception as e:
            print(f"  [warn] Failed to load global texture image: {e}")

    parts_list =[]

    # Safe Visuals Extractor to normalize trimesh length discrepancies
    def extract_visuals(mesh, vis, fallback_tex):
        uv_coords = None
        tex_image = None
        vertex_cols = None

        if hasattr(vis, 'uv') and vis.uv is not None and len(vis.uv) > 0:
            if len(vis.uv) == len(mesh.faces) * 3:
                expanded = np.zeros((len(mesh.vertices), 2))
                for fi, face in enumerate(mesh.faces):
                    for ci, vi in enumerate(face):
                        expanded[vi] = vis.uv[fi * 3 + ci]
                uv_coords = expanded
            elif len(vis.uv) == len(mesh.vertices):
                uv_coords = vis.uv
            # Notice: No padding fallback here anymore. If it fails, it cleanly stays None!

            if hasattr(vis, 'material'):
                mat = vis.material
                if hasattr(mat, 'image') and mat.image is not None:
                    try:
                        tex_image = np.array(mat.image.convert('RGB'))
                    except Exception:
                        pass
                elif hasattr(mat, 'materials'):
                    for m in mat.materials:
                        if hasattr(m, 'image') and m.image is not None:
                            try:
                                tex_image = np.array(m.image.convert('RGB'))
                                break
                            except Exception:
                                pass
            
            if tex_image is None:
                tex_image = fallback_tex

        elif hasattr(vis, 'vertex_colors'):
            try:
                vc = vis.vertex_colors
                if vc is not None and len(vc) == len(mesh.vertices):
                    vertex_cols = vc[:, :3]
            except Exception:
                pass

        if vertex_cols is None and uv_coords is None:
            if hasattr(vis, 'material') and hasattr(vis.material, 'main_color'):
                c = vis.material.main_color[:3]
                vertex_cols = np.tile(c, (len(mesh.vertices), 1)).astype(np.uint8)

        return uv_coords, tex_image, vertex_cols

    # Manual .mtl parser bypassing standard trimesh resolver
    def resolve_mtl_texture(obj_path, img_dir):
        mtl_filename = None
        try:
            with open(obj_path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    if line.startswith('mtllib '):
                        mtl_filename = line.strip().split(maxsplit=1)[1]
                        break
        except Exception:
            pass
            
        if mtl_filename:
            mtl_path = Path(obj_path).parent / mtl_filename
            if mtl_path.exists():
                try:
                    with open(mtl_path, 'r', encoding='utf-8', errors='ignore') as f:
                        for line in f:
                            if line.strip().startswith('map_Kd '):
                                tex_filename = line.strip().split(maxsplit=1)[1]
                                tex_name = Path(tex_filename).name
                                tex_path = Path(img_dir) / tex_name
                                if tex_path.exists():
                                    return np.array(Image.open(tex_path).convert('RGB'))
                except Exception:
                    pass
        return None

    for part_info in data.get("parts",[]):
        density = parse_density(part_info.get("density", "1.0 g/cm^3"))
        part_name = part_info.get("name", "unknown_part")

        for obj_name in part_info.get("obj",[]):
            obj_path = Path(dataset_dir) / "partseg" / str(object_id) / "objs" / f"{obj_name}.obj"
            if not obj_path.exists():
                continue

            try:
                # Critical Fix: process=True forces trimesh to unroll vertices at UV seams properly
                loaded = trimesh.load(str(obj_path), process=True)
            except Exception:
                continue

            mtl_tex = resolve_mtl_texture(obj_path, img_dir)
            part_fallback = mtl_tex if mtl_tex is not None else global_texture

            if isinstance(loaded, trimesh.Scene):
                for geom_name, geom in loaded.geometry.items():
                    uv_coords, tex_image, vertex_cols = extract_visuals(geom, geom.visual, part_fallback)
                    parts_list.append({
                        "mesh":          geom,
                        "density":       density,
                        "name":          f"{part_name}_{obj_name}_{geom_name}",
                        "uv":            uv_coords,
                        "texture":       tex_image,
                        "vertex_colors": vertex_cols,
                    })
            else:
                uv_coords, tex_image, vertex_cols = extract_visuals(loaded, loaded.visual, part_fallback)
                parts_list.append({
                    "mesh":         loaded,
                    "density":      density,
                    "name":         f"{part_name}_{obj_name}",
                    "uv":           uv_coords,
                    "texture":      tex_image,
                    "vertex_colors": vertex_cols,
                })

    return parts_list

def run_pipeline(dataset_dir: str, object_id: str, output_dir: str = ".") -> bool:
    import numpy as np
    import matplotlib.pyplot as plt
    import trimesh
    import trimesh.visual
    import cv2

    print(f"\n  Loading object {object_id} ...")
    parts = load_object_parts(dataset_dir, object_id)
    if not parts:
        print("  Error: No parts loaded.")
        return False

    obj_out_dir = os.path.join(output_dir, str(object_id))
    os.makedirs(obj_out_dir, exist_ok=True)

# --- Kinematics ---
    total_mass = 0.0
    com_num = np.zeros(3)
    for p in parts:
        mesh = p["mesh"]
        # Try real volume first; fallback to convex hull only if the mesh is completely broken
        if mesh.is_watertight and mesh.volume > 1e-6:
            vol = mesh.volume
        else:
            try:
                vol = mesh.convex_hull.volume
            except Exception:
                vol = abs(mesh.volume) if mesh.volume else 0.0
                
        mass = vol * p["density"]
        total_mass += mass
        
        # Use physical volumetric center of mass instead of vertex geometric average
        try:
            c_mass = mesh.center_mass
        except Exception:
            c_mass = mesh.centroid
        com_num += c_mass * mass

    global_com = com_num / total_mass if total_mass > 0 else np.zeros(3)
    print(f"  Total Mass : {total_mass:.4f} kg")
    print(f"  Center of Mass : {global_com}")

    raw_path = os.path.join(obj_out_dir, f"{object_id}_raw.ply")
    combined_raw = trimesh.util.concatenate([p["mesh"] for p in parts])
    combined_raw.export(raw_path)

    g = np.array([0, 0, -9.81])
    weight = total_mass * g
    
    # CRITICAL FIX 1: Pre-calculate the GLOBAL torque min/max across all parts.
    # This prevents the vertical pie-slice striping artifact!
    all_torques = []
    for p in parts:
        verts = p["mesh"].vertices
        torques = np.cross(global_com - verts, weight)
        all_torques.append(np.linalg.norm(torques, axis=1))
        
    global_min_torque = min([m.min() for m in all_torques]) if all_torques else 0
    global_max_torque = max([m.max() for m in all_torques]) if all_torques else 1
    global_rng = global_max_torque - global_min_torque

    all_verts, all_faces, all_colors = [], [],[]
    offset = 0
    cmap = plt.get_cmap("jet")

    for p, mags in zip(parts, all_torques):
        mesh = p["mesh"]
        norm = (mags - global_min_torque) / global_rng if global_rng > 1e-6 else np.zeros_like(mags)
        colors = (cmap(norm)[:, :3] * 255).astype("uint8")

        all_verts.append(mesh.vertices)
        all_faces.append(mesh.faces + offset)
        all_colors.append(colors)
        offset += len(mesh.vertices)

    cv_verts = np.vstack(all_verts)
    cc = np.vstack(all_colors)
    
    torque_mesh = trimesh.Trimesh(vertices=cv_verts, faces=np.vstack(all_faces), process=False)
    torque_mesh.visual = trimesh.visual.ColorVisuals(
        mesh=torque_mesh,
        vertex_colors=np.hstack([cc, np.full((len(cc), 1), 255, dtype="uint8")])
    )
    torque_mesh.export(os.path.join(obj_out_dir, f"{object_id}_torque.ply"))

    # --- Setup Raycasters ---
    print(f"  Generating 20-view RGB & Areal Mass Heatmaps (Barycentric UV)...")
    resolution = (256, 256)
    min_b = cv_verts.min(axis=0)
    max_b = cv_verts.max(axis=0)
    center = (max_b + min_b) / 2.0
    extent = max(max_b[0] - min_b[0], max_b[1] - min_b[1], max_b[2] - min_b[2]) * 1.2
    radius = np.linalg.norm(max_b - center)

    views =[
        (0, 60), (60, 60), (120, 60), (180, 60), (240, 60), (300, 60),
        (0, 0), (60, 0), (120, 0), (180, 0), (240, 0), (300, 0),
        (0, -60), (60, -60), (120, -60), (180, -60), (240, -60), (300, -60),
        (0, 90), (0, -90)
    ]

    part_intersectors =[]
    for p in parts:
        # CRITICAL FIX 2: Do NOT use target_hull = p["mesh"].convex_hull! 
        # Raycasting against the convex hull fills in the empty inside of vases/bowls.
        try:
            mass_ix = trimesh.ray.ray_pyembree.RayMeshIntersector(p["mesh"])
            rgb_ix = trimesh.ray.ray_pyembree.RayMeshIntersector(p["mesh"])
        except Exception:
            mass_ix = trimesh.ray.ray_triangle.RayMeshIntersector(p["mesh"])
            rgb_ix = trimesh.ray.ray_triangle.RayMeshIntersector(p["mesh"])
        part_intersectors.append((p, mass_ix, rgb_ix))

    # --- Render Views ---
    for az, el in views:
        areal_mass_map = np.zeros(resolution)
        rgb_map = np.zeros((resolution[0], resolution[1], 3), dtype=np.uint8)
        z_buffer = np.full(resolution, np.inf)

        az_rad = math.radians(az)
        el_rad = math.radians(el)
        D = np.array([math.cos(el_rad) * math.cos(az_rad), math.cos(el_rad) * math.sin(az_rad), math.sin(el_rad)])

        cam_pos = center + D * (radius + 1.0)
        forward = -D
        up = np.array([0.0, 1.0, 0.0]) if abs(forward[2]) > 0.99 else np.array([0.0, 0.0, 1.0])
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        cam_up = np.cross(right, forward)
        cam_up /= np.linalg.norm(cam_up)

        # Microscopic sub-pixel offset to prevent exact alignment with vertical geometry walls
        jitter = extent * 1.379e-5
        xs = np.linspace(-extent/2, extent/2, resolution[1]) + jitter
        ys = np.linspace(extent/2, -extent/2, resolution[0]) + jitter
        xx, yy = np.meshgrid(xs, ys)
        origins = cam_pos + xx.ravel()[:, None] * right + yy.ravel()[:, None] * cam_up
        vectors = np.tile(forward, (len(origins), 1))

        for p, mass_ix, rgb_ix in part_intersectors:
            # --- A. Areal Mass ---
            loc_m, idx_m, _ = mass_ix.intersects_location(origins, vectors)
            ray_hits = {}
            for loc, r_id in zip(loc_m, idx_m):
                ray_hits.setdefault(int(r_id),[]).append(loc)

            for r_id, hits in ray_hits.items():
                dists = [np.dot(pt - origins[r_id], forward) for pt in hits]
                
                # CRITICAL FIX 3: Strict Rounding Deduplication.
                # If a ray hits an edge shared by two triangles, it returns 2 duplicate hits.
                # Rounding to 4 decimals (0.1mm) and applying set() merges duplicates perfectly.
                # This guarantees that pairwise odd/even matching works the same from EVERY angle!
                unique_dists = sorted(list(set(np.round(dists, decimals=4))))
                
                thick = sum([unique_dists[i+1] - unique_dists[i] for i in range(0, len(unique_dists) - 1, 2)])
                areal_mass_map[r_id // resolution[1], r_id % resolution[1]] += thick * p["density"]

            # --- B. Z-Buffered UV RGB Texturing ---
            loc_rgb, idx_rgb, tri_rgb = rgb_ix.intersects_location(origins, vectors)
            if len(loc_rgb) == 0:
                continue

            # Critical Fix: Backface Culling (Stops Internal Z-Fighting)
            normals = p["mesh"].face_normals[tri_rgb]
            front_facing = np.sum(normals * (-forward), axis=1) > -1e-4
            if not np.any(front_facing):
                continue
            
            idx_rgb, tri_rgb, loc_rgb, normals = idx_rgb[front_facing], tri_rgb[front_facing], loc_rgb[front_facing], normals[front_facing]

            dists_rgb = np.dot(loc_rgb - cam_pos, forward)
            
            # Keep closest hit
            sort_idx = np.argsort(dists_rgb)
            idx_rgb, tri_rgb, loc_rgb, dists_rgb, normals = idx_rgb[sort_idx], tri_rgb[sort_idx], loc_rgb[sort_idx], dists_rgb[sort_idx], normals[sort_idx]
            
            _, unique = np.unique(idx_rgb, return_index=True)
            idx_rgb, tri_rgb, loc_rgb, dists_rgb, normals = idx_rgb[unique], tri_rgb[unique], loc_rgb[unique], dists_rgb[unique], normals[unique]

            rows, cols = idx_rgb // resolution[1], idx_rgb % resolution[1]
            z_mask = dists_rgb < z_buffer[rows, cols]
            
            idx_rgb, tri_rgb, loc_rgb, dists_rgb, normals = idx_rgb[z_mask], tri_rgb[z_mask], loc_rgb[z_mask], dists_rgb[z_mask], normals[z_mask]
            rows, cols = rows[z_mask], cols[z_mask]
            
            if len(idx_rgb) == 0:
                continue

            z_buffer[rows, cols] = dists_rgb
            mesh = p["mesh"]
            base_colors = np.full((len(idx_rgb), 3), [180, 180, 180], dtype=np.uint8)

            # Barycentric UV Image Mapping
            faces = mesh.faces[tri_rgb]
            v0, v1, v2 = mesh.vertices[faces[:, 0]], mesh.vertices[faces[:, 1]], mesh.vertices[faces[:, 2]]
            v0v1, v0v2, v0p = v1 - v0, v2 - v0, loc_rgb - v0
            
            d00, d01 = np.sum(v0v1*v0v1, axis=1), np.sum(v0v1*v0v2, axis=1)
            d11, d20, d21 = np.sum(v0v2*v0v2, axis=1), np.sum(v0p*v0v1, axis=1), np.sum(v0p*v0v2, axis=1)
            
            # Critical Fix: Smooth out degenerate edge hits instead of letting them explode
            denom = d00 * d11 - d01 * d01
            denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
            
            v = (d11 * d20 - d01 * d21) / denom
            w = (d00 * d21 - d01 * d20) / denom
            u = 1.0 - v - w
            
            # Critical Fix: Clamp Barycentric coords to prevent UV wrapping on precise edge pixels
            u = np.clip(u, 0.0, 1.0)
            v = np.clip(v, 0.0, 1.0)
            w = np.clip(w, 0.0, 1.0)
            summ = u + v + w
            u /= summ
            v /= summ
            w /= summ
            
            if p["vertex_colors"] is not None and len(p["vertex_colors"]) == len(mesh.vertices):
                vc = p["vertex_colors"]
                vc0 = vc[faces[:, 0], :3]
                vc1 = vc[faces[:, 1], :3]
                vc2 = vc[faces[:, 2], :3]
                base_colors = (u[:, None]*vc0 + v[:, None]*vc1 + w[:, None]*vc2).astype(np.uint8)

            elif p["texture"] is not None and p["uv"] is not None and len(p["uv"]) == len(mesh.vertices):
                uvs = p["uv"]
                uv0, uv1, uv2 = uvs[faces[:, 0]], uvs[faces[:, 1]], uvs[faces[:, 2]]
                hit_uv = (u[:, None]*uv0 + v[:, None]*uv1 + w[:, None]*uv2) % 1.0
                
                img_h, img_w = p["texture"].shape[:2]
                px = np.clip((hit_uv[:, 0] * img_w).astype(int), 0, img_w - 1)
                py = np.clip(((1.0 - hit_uv[:, 1]) * img_h).astype(int), 0, img_h - 1)
                base_colors = p["texture"][py, px]

            # Standard Cosine Shading
            cos_theta = np.clip(np.abs(np.sum(normals * (-forward), axis=1)), 0.3, 1.0)
            shaded = (base_colors * cos_theta[:, None]).astype(np.uint8)
            rgb_map[rows, cols] = shaded[:, ::-1] # Save in BGR

        # Export Maps
        normalized = cv2.normalize(areal_mass_map, None, 0, 255, cv2.NORM_MINMAX) if areal_mass_map.max() > 0 else np.zeros_like(areal_mass_map)
        hm_colored = cv2.applyColorMap(normalized.astype(np.uint8), cv2.COLORMAP_TURBO)
        hm_colored[areal_mass_map < 1e-4] = [0, 0, 0]

        cv2.imwrite(os.path.join(obj_out_dir, f"{object_id}_areal_mass_az{az}_el{el}.png"), hm_colored)
        cv2.imwrite(os.path.join(obj_out_dir, f"{object_id}_rgb_az{az}_el{el}.png"), rgb_map)

    print(f"  Exported 20 views (Mass + High-Res Textures) to '{obj_out_dir}/'")
    return True