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
    return [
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

    # Global texture atlas fallback (used only if mesh has no UV of its own)
    global_texture = None
    img_dir = Path(dataset_dir) / "partseg" / str(object_id) / "images"
    possible_imgs = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
    if possible_imgs:
        try:
            global_texture = np.array(Image.open(possible_imgs[0]).convert('RGB'))
        except Exception as e:
            print(f"  [warn] Failed to load texture image: {e}")

    parts_list = []
    for part_info in data.get("parts", []):
        density = parse_density(part_info.get("density", "1.0 g/cm^3"))
        part_name = part_info.get("name", "unknown_part")

        for obj_name in part_info.get("obj", []):
            obj_path = Path(dataset_dir) / "partseg" / str(object_id) / "objs" / f"{obj_name}.obj"
            if not obj_path.exists():
                continue

            try:
                loaded = trimesh.load(str(obj_path), process=False)  # no force
            except Exception:
                continue

            # Flatten scene → single mesh WITHOUT touching .visual
            if isinstance(loaded, trimesh.Scene):
                sub_meshes = []
                for geom_name, geom in loaded.geometry.items():
                    vis = geom.visual
                    
                    # Extract UV + texture from THIS sub-mesh before concatenation destroys it
                    uv_coords = None
                    tex_image = None
                    vertex_cols = None

                    if hasattr(vis, 'uv') and vis.uv is not None and len(vis.uv) > 0:
                        uv_coords = vis.uv
                        if hasattr(vis, 'material') and hasattr(vis.material, 'image') \
                        and vis.material.image is not None:
                            try:
                                tex_image = np.array(vis.material.image.convert('RGB'))
                            except Exception:
                                pass
                        if tex_image is None:
                            tex_image = global_texture

                    elif hasattr(vis, 'vertex_colors'):
                        try:
                            vc = vis.vertex_colors
                            if vc is not None and len(vc) == len(geom.vertices):
                                vertex_cols = vc[:, :3]
                        except Exception:
                            pass

                    sub_meshes.append({
                        "mesh": geom,
                        "uv": uv_coords,
                        "texture": tex_image,
                        "vertex_colors": vertex_cols,
                    })

                # Don't concatenate into one mesh — keep sub-meshes separate
                # so each retains its own UV/color data
                for sm in sub_meshes:
                    parts_list.append({
                        "mesh":          sm["mesh"],
                        "density":       density,
                        "name":          f"{part_name}_{obj_name}_{geom_name}",
                        "uv":            sm["uv"],
                        "texture":       sm["texture"],
                        "vertex_colors": sm["vertex_colors"],
                    })
            else:
                mesh = loaded

            if mesh is None or len(mesh.vertices) == 0:
                continue

            # --- Extract UV + texture NOW, before any visual mutation ---
            uv_coords   = None
            tex_image   = None
            vertex_cols = None

            vis = mesh.visual
            # Handle face-corner UVs (len == len(faces)*3)
            if hasattr(vis, 'uv') and vis.uv is not None and len(vis.uv) == len(mesh.faces) * 3:
                # Expand to per-vertex by taking the first UV per vertex index
                expanded = np.zeros((len(mesh.vertices), 2))
                for fi, face in enumerate(mesh.faces):
                    for ci, vi in enumerate(face):
                        expanded[vi] = vis.uv[fi * 3 + ci]
                uv_coords = expanded
                # Try to get the texture image from the material
                if hasattr(vis, 'material'):
                    mat = vis.material
                    if hasattr(mat, 'image') and mat.image is not None:
                        try:
                            tex_image = np.array(mat.image.convert('RGB'))
                        except Exception:
                            pass
                if tex_image is None:
                    tex_image = global_texture   # fallback to atlas

            elif hasattr(vis, 'vertex_colors'):
                try:
                    vc = vis.vertex_colors
                    if vc is not None and len(vc) == len(mesh.vertices):
                        vertex_cols = vc[:, :3]
                except Exception:
                    pass

            if vertex_cols is None and uv_coords is None:
                # Last resort: try material flat color
                if hasattr(vis, 'material') and hasattr(vis.material, 'main_color'):
                    c = vis.material.main_color[:3]
                    vertex_cols = np.tile(c, (len(mesh.vertices), 1)).astype(np.uint8)

            parts_list.append({
                "mesh":         mesh,
                "density":      density,
                "name":         f"{part_name}_{obj_name}",
                "uv":           uv_coords,    # np.ndarray (N,2) or None
                "texture":      tex_image,    # np.ndarray (H,W,3) or None
                "vertex_colors": vertex_cols, # np.ndarray (N,3) or None
            })

    return parts_list
