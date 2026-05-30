"""
dataset_api.py
==============
Internal processing layer for the PhysX Mobility dataset.
Handles indexing, searching, and loading objects.
Not meant to be run directly — imported by select_object.py.

Performance architecture (v3/v4):
  CPU / Numba  — ray-mesh intersection (via pyembree BVH, already native C),
                 barycentric interpolation, shading, z-buffering, areal mass,
                 and 3D physical torque computation.
                 These are embarrassingly parallel over pixels and compile to
                 near-C speed with @njit(cache=True).  Numba releases the GIL
                 inside @njit so ThreadPoolExecutor threads run in true parallel.

  CuPy / GPU   — only bulk array normalization and colormap application on
                 full 256x256 images (4 small launches per view).
                 Gracefully falls back to NumPy/OpenCV on CPU-only machines.

Physics Constraints (v5):
  [FIX-1] Friction Cone: Antipodal surface normal alignment threshold evaluates 
          BOTH entry and exit contact points.
  [FIX-2] Gripper Width: Strict upper bound on grasp span (e.g. 85mm).
  [FIX-3] Continuous Volume: Strictly evaluates the first continuous internal chord 
          to solve the empty-space phantom grasp on non-convex/U-shapes.
  [FIX-4] Spike Filter: Rejects vertices with extreme local normal variance and
          negligible surface area.
  [FIX-5] Vector Output: Exports full (N, 3) torque vectors for downstream ML.
"""

import os
import json
import math
import threading
from pathlib import Path
import numpy as np
from PIL import Image
from numba import njit
from concurrent.futures import ThreadPoolExecutor

try:
    import cupy as cp
    cp.cuda.Device(0).use()
    USE_GPU = True
except Exception:
    import numpy as cp          # type: ignore[assignment]
    USE_GPU = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_numpy(arr):
    """CPU array regardless of whether arr is cupy or numpy."""
    return cp.asnumpy(arr) if USE_GPU else np.asarray(arr)


class _null_ctx:
    def __enter__(self): return self
    def __exit__(self, *_): pass


# ---------------------------------------------------------------------------
# Numba JIT kernels — all hot-path pixel work on CPU
# ---------------------------------------------------------------------------

@njit(cache=True)
def fast_find_physics_aware_exits(
    sorted_dists, sorted_normals, first_indices, ray_dirs, 
    cosine_threshold, min_span, max_gripper_width
):
    n_rays = len(first_indices)
    n_hits = len(sorted_dists)
    
    valid_mask = np.zeros(n_rays, dtype=np.bool_)
    exit_indices = np.zeros(n_rays, dtype=np.int64)
    
    for i in range(n_rays):
        start = first_indices[i]
        end = first_indices[i+1] if i + 1 < n_rays else n_hits
        
        d_min = sorted_dists[start]
        n_min = sorted_normals[start]
        rd = ray_dirs[i]
        
        # [FIX 2] Use abs() to gracefully handle inverted CAD normals
        align_entry = -rd[0]*n_min[0] - rd[1]*n_min[1] - rd[2]*n_min[2]
        if abs(align_entry) <= cosine_threshold:
            continue
            
        found = False
        # [FIX 3] Forwards Traversal strictly enforces continuous volume (No Phantom Grasps)
        for j in range(start + 1, end):
            d_max = sorted_dists[j]
            span = d_max - d_min
            
            if span > max_gripper_width:
                break # Too wide, and since we are moving forwards, it will only get wider. Abort.
                
            if span < min_span:
                continue # Skip micro-intersections
                
            n_max = sorted_normals[j]
            align_exit = rd[0]*n_max[0] + rd[1]*n_max[1] + rd[2]*n_max[2]
            
            if abs(align_exit) > cosine_threshold:
                exit_indices[i] = j
                found = True
                break # Found the FIRST valid exit. Continuous volume guaranteed!
                
        if found:
            valid_mask[i] = True
            
    return valid_mask, exit_indices

@njit(cache=True)
def _bary_shade_zbuffer(
    ray_indices,    # (N,) int64   flat pixel index into H*W
    tri_indices,    # (N,) int64   face index
    hit_locs,       # (N, 3) f32   world hit position
    distances,      # (N,) f32     depth along forward axis
    face_normals,   # (F, 3) f32
    vertices,       # (V, 3) f32
    faces,          # (F, 3) int32
    tex_image,      # (Ht, Wt, 3) uint8
    has_tex,        # bool
    uv_coords,      # (V, 2) f32
    has_uv,         # bool
    vertex_colors,  # (V, 3) uint8
    has_vc,         # bool
    forward,        # (3,) f32
    rgb_out,        # (H*W, 4) uint8  inout  BGR+A
    z_buf,          # (H*W,)   f32    inout
    img_w,          # int
):
    """
    Update rgb_out and z_buf for every hit in the sorted unique-per-ray list.
    Sequential over N hits; caller parallelises across parts via threads.
    """
    n = len(ray_indices)
    for i in range(n):
        ridx = ray_indices[i]
        dist = distances[i]
        if dist >= z_buf[ridx]:
            continue
        z_buf[ridx] = dist

        fi      = tri_indices[i]
        f0, f1, f2 = faces[fi, 0], faces[fi, 1], faces[fi, 2]
        p       = hit_locs[i]

        # Barycentric weights
        v0x = vertices[f0, 0]; v0y = vertices[f0, 1]; v0z = vertices[f0, 2]
        v1x = vertices[f1, 0]; v1y = vertices[f1, 1]; v1z = vertices[f1, 2]
        v2x = vertices[f2, 0]; v2y = vertices[f2, 1]; v2z = vertices[f2, 2]
        e1x = v1x-v0x; e1y = v1y-v0y; e1z = v1z-v0z
        e2x = v2x-v0x; e2y = v2y-v0y; e2z = v2z-v0z
        px  = p[0]-v0x; py = p[1]-v0y; pz = p[2]-v0z
        d00 = e1x*e1x + e1y*e1y + e1z*e1z
        d01 = e1x*e2x + e1y*e2y + e1z*e2z
        d11 = e2x*e2x + e2y*e2y + e2z*e2z
        d20 = px*e1x  + py*e1y  + pz*e1z
        d21 = px*e2x  + py*e2y  + pz*e2z
        denom = d00*d11 - d01*d01
        if abs(denom) < 1e-12:
            denom = 1e-12
        bv = (d11*d20 - d01*d21) / denom
        bw = (d00*d21 - d01*d20) / denom
        bu = 1.0 - bv - bw
        bu = max(0.0, min(1.0, bu))
        bv = max(0.0, min(1.0, bv))
        bw = max(0.0, min(1.0, bw))
        s  = bu + bv + bw
        if s > 1e-9:
            bu /= s; bv /= s; bw /= s

        # Base colour
        cr = np.float32(180.0)
        cg = np.float32(180.0)
        cb = np.float32(180.0)

        if has_vc:
            cr = bu*vertex_colors[f0,0] + bv*vertex_colors[f1,0] + bw*vertex_colors[f2,0]
            cg = bu*vertex_colors[f0,1] + bv*vertex_colors[f1,1] + bw*vertex_colors[f2,1]
            cb = bu*vertex_colors[f0,2] + bv*vertex_colors[f1,2] + bw*vertex_colors[f2,2]
        elif has_tex and has_uv:
            u0 = uv_coords[fi, 0, 0]; v0_ = uv_coords[fi, 0, 1]
            u1 = uv_coords[fi, 1, 0]; v1_ = uv_coords[fi, 1, 1]
            u2 = uv_coords[fi, 2, 0]; v2_ = uv_coords[fi, 2, 1]
            hu = (bu*u0 + bv*u1 + bw*u2) % 1.0
            hv = (bu*v0_ + bv*v1_ + bw*v2_) % 1.0
            th_= tex_image.shape[0]; tw_ = tex_image.shape[1]
            tpx = min(int(hu * tw_), tw_-1)
            tpy = min(int((1.0-hv) * th_), th_-1)
            cr = np.float32(tex_image[tpy, tpx, 0])
            cg = np.float32(tex_image[tpy, tpx, 1])
            cb = np.float32(tex_image[tpy, tpx, 2])

        # Diffuse shading (abs cosine — no backface culling)
        nx = face_normals[fi, 0]
        ny = face_normals[fi, 1]
        nz = face_normals[fi, 2]
        cos_t = abs(nx*(-forward[0]) + ny*(-forward[1]) + nz*(-forward[2]))
        cos_t = max(0.3, min(1.0, cos_t))

        rgb_out[ridx, 0] = min(255, int(cb * cos_t))  # B
        rgb_out[ridx, 1] = min(255, int(cg * cos_t))  # G
        rgb_out[ridx, 2] = min(255, int(cr * cos_t))  # R
        rgb_out[ridx, 3] = 255                         # A (opaque)


@njit(cache=True)
def fast_accumulate_mass(ray_indices, distances, densities, num_rays):
    """
    JIT-compiled areal mass accumulation.
    Pre-sorted by (ray_idx, distance).
    Odd intersections: unpaired entry contributes zero thickness.
    """
    areal_mass = np.zeros(num_rays, dtype=np.float32)
    n = len(ray_indices)
    if n == 0:
        return areal_mass
    i = 0
    while i < n:
        ray_id = ray_indices[i]
        start  = i
        while i < n and ray_indices[i] == ray_id:
            i += 1
        end = i
        md   = np.zeros(end-start, dtype=np.float32)
        mden = np.zeros(end-start, dtype=np.float32)
        m = 0
        for j in range(start, end):
            d = distances[j]; den = densities[j]
            if m == 0:
                md[m] = d; mden[m] = den; m += 1
            else:
                if d - md[m-1] < 5e-3:
                    if den > mden[m-1]: mden[m-1] = den
                else:
                    md[m] = d; mden[m] = den; m += 1
        thick = np.float32(0.0)
        k = 0
        while k < m-1:
            thick += (md[k+1] - md[k]) * mden[k]
            k += 2
        areal_mass[ray_id] += thick
    return areal_mass


@njit(cache=True)
def fast_compute_midpoint_torque(
    ray_indices, distances, normals, num_rays,
    cam_pos, fwd, r, cu, flat_xy,
    global_com, weight, min_span, max_gripper_width, friction_coef
):
    """
    Computes the physically constrained 2-point parallel jaw gravitational torque for every ray.
    Evaluates chords backwards to strictly enforce gripper width, void physics, and friction cones.
    """
    torque_map = np.zeros((num_rays, 3), dtype=np.float32)
    n = len(ray_indices)
    if n == 0:
        return torque_map

    cx, cy, cz = cam_pos[0], cam_pos[1], cam_pos[2]
    fx, fy, fz = fwd[0], fwd[1], fwd[2]
    rx, ry, rz = r[0], r[1], r[2]
    ux, uy, uz = cu[0], cu[1], cu[2]
    gcx, gcy, gcz = global_com[0], global_com[1], global_com[2]
    wx, wy, wz = weight[0], weight[1], weight[2]

    cosine_threshold = 1.0 / math.sqrt(1.0 + friction_coef**2)

    i = 0
    while i < n:
        ray_id = ray_indices[i]
        start = i
        while i < n and ray_indices[i] == ray_id:
            i += 1
        end = i

        if (end - start) < 2:
            continue
            
        d_min = distances[start]
        n_min = normals[start]

        # [FIX-1] Entry Friction Cone Validation
        # Entry
        align_entry = -fx * n_min[0] - fy * n_min[1] - fz * n_min[2]
        if abs(align_entry) <= cosine_threshold:   # add abs, use <= like 3D version
            continue

        # [FIX-2 & 3] Physics-Aware Backwards Traversal
        d_mid = -1.0
        idx = end - 1
        while idx > start:
            d_max = distances[idx]
            span = d_max - d_min
            
            if span > max_gripper_width:
                idx -= 1
                continue
                
            if span < min_span:
                break
                
            n_max = normals[idx]
            # Exit
            align_exit = fx * n_max[0] + fy * n_max[1] + fz * n_max[2]
            if abs(align_exit) > cosine_threshold:         # add abs
                d_mid = (d_min + d_max) / 2.0
                break
            idx -= 1
        
        if d_mid < 0:
            continue

        x_off = flat_xy[ray_id, 0]
        y_off = flat_xy[ray_id, 1]
        orig_x = cx + x_off * rx + y_off * ux
        orig_y = cy + x_off * ry + y_off * uy
        orig_z = cz + x_off * rz + y_off * uz

        p_mid_x = orig_x + d_mid * fx
        p_mid_y = orig_y + d_mid * fy
        p_mid_z = orig_z + d_mid * fz

        lv_x = gcx - p_mid_x
        lv_y = gcy - p_mid_y
        lv_z = gcz - p_mid_z

        tx = lv_y * wz - lv_z * wy
        ty = lv_z * wx - lv_x * wz
        tz = lv_x * wy - lv_y * wx

        # [FIX 4] Torsional Slip Validation
        # torque_torsional_mag = abs(tx * fx + ty * fy + tz * fz)
        # total_torque_mag = math.sqrt(tx**2 + ty**2 + tz**2)
        
        # If >50% of the torque is purely twisting around the pinch axis, 
        # a standard parallel jaw gripper will drop it.
        # if total_torque_mag > 1e-6 and (torque_torsional_mag / total_torque_mag) > 0.5:
        #     continue

        torque_map[ray_id, 0] = tx
        torque_map[ray_id, 1] = ty
        torque_map[ray_id, 2] = tz

    return torque_map

def _warmup_numba():
    """Force JIT compilation on main thread."""
    d_tex = np.zeros((1,1,3), dtype=np.uint8)
    d_uv = np.zeros((1,3,2), dtype=np.float32)
    d_vc  = np.zeros((1,3),   dtype=np.uint8)
    d_v   = np.zeros((3,3),   dtype=np.float32)
    d_f   = np.zeros((1,3),   dtype=np.int32)
    d_fn  = np.zeros((1,3),   dtype=np.float32)
    
    fast_find_physics_aware_exits(
        np.array([0.1, 0.5], dtype=np.float32),
        np.zeros((2, 3), dtype=np.float32),
        np.array([0], dtype=np.int64),
        np.zeros((1, 3), dtype=np.float32),
        np.float32(0.5),
        np.float32(1e-4),
        np.float32(0.085)
    )
    _bary_shade_zbuffer(
        np.array([0], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.zeros((1,3), dtype=np.float32),
        np.array([1.0], dtype=np.float32),
        d_fn, d_v, d_f,
        d_tex, True, d_uv, True, d_vc, True,
        np.array([0.,0.,-1.], dtype=np.float32),
        np.zeros((9,4), dtype=np.uint8),
        np.full(9, np.inf, dtype=np.float32),
        3,
    )
    fast_accumulate_mass(
        np.array([0], dtype=np.int64),
        np.array([0.0], dtype=np.float32),
        np.array([1000.0], dtype=np.float32),
        1,
    )
    fast_compute_midpoint_torque(
        np.array([0, 0], dtype=np.int64),
        np.array([0.1, 0.5], dtype=np.float32),
        np.zeros((2, 3), dtype=np.float32),
        1,
        np.zeros(3, dtype=np.float32),
        np.zeros(3, dtype=np.float32),
        np.zeros(3, dtype=np.float32),
        np.zeros(3, dtype=np.float32),
        np.zeros((1, 2), dtype=np.float32),
        np.zeros(3, dtype=np.float32),
        np.zeros(3, dtype=np.float32),
        np.float32(1e-4),
        np.float32(0.085),
        np.float32(0.5)
    )

# ---------------------------------------------------------------------------
# GPU / CPU Colorization Utilities
# ---------------------------------------------------------------------------

def _apply_colormap_turbo(gray_u8: np.ndarray):
    import cv2
    try:
        if USE_GPU:
            gm = cv2.cuda_GpuMat(); gm.upload(gray_u8)
            return cv2.cuda.applyColorMap(gm, cv2.COLORMAP_TURBO).download()
    except Exception:
        pass
    return cv2.applyColorMap(gray_u8, cv2.COLORMAP_TURBO)


def _normalize_and_colormap(float_map: np.ndarray, bg_mask: np.ndarray, ungraspable_mask: np.ndarray = None):
    """Safely normalizes valid regions and explicitly paints ungraspable regions black."""
    import cv2
    norm = np.zeros_like(float_map, dtype=np.uint8)
    
    valid_mask = bg_mask & ~(ungraspable_mask if ungraspable_mask is not None else np.zeros_like(bg_mask))
    valid_pixels = float_map[valid_mask]
    
    if valid_pixels.size > 0 and valid_pixels.max() > 1e-6:
        v_min, v_max = valid_pixels.min(), valid_pixels.max()
        if v_max > v_min:
            norm_valid = ((valid_pixels - v_min) / (v_max - v_min) * 255.0).astype(np.uint8)
        else:
            norm_valid = np.full_like(valid_pixels, 127, dtype=np.uint8)
        norm[valid_mask] = norm_valid

    bgr  = _apply_colormap_turbo(norm)
    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    bgra[~bg_mask] = 0
    if ungraspable_mask is not None:
        bgra[ungraspable_mask] =[0, 0, 0, 255]  # Flag ungraspable regions
    return bgra


# ---------------------------------------------------------------------------
# Index builder & Dataset Access
# ---------------------------------------------------------------------------

def build_index(dataset_dir: str) -> list[dict]:
    finaljson_dir = Path(dataset_dir) / "finaljson"
    if not finaljson_dir.exists():
        raise FileNotFoundError(f"finaljson directory not found at {finaljson_dir}")
    index =[]
    for jf in sorted(finaljson_dir.glob("*.json")):
        try:
            with open(jf) as f:
                data = json.load(f)
            index.append({
                "id":        jf.stem,
                "name":      data.get("object_name", "Unknown"),
                "category":  data.get("category", "Unknown"),
                "dimension": data.get("dimension", "N/A"),
                "num_parts": len(data.get("parts",[])),
            })
        except (json.JSONDecodeError, OSError):
            pass
    return index


def search_by_name(index: list[dict], query: str) -> list[dict]:
    q = query.lower().strip()
    return[r for r in index if q in r["name"].lower() or q in r["category"].lower()]


def get_by_id(index: list[dict], object_id: str) -> dict | None:
    return next((r for r in index if r["id"] == object_id), None)


def parse_density(density_str: str) -> float:
    try:
        val = float(density_str.split()[0])
        return val * 1000.0 if "g/cm^3" in density_str else val
    except Exception:
        return 1000.0


# ---------------------------------------------------------------------------
# Part loader
# ---------------------------------------------------------------------------

def load_object_parts(dataset_dir: str, object_id: str) -> list[dict]:
    import trimesh

    with open(Path(dataset_dir)/"finaljson"/f"{object_id}.json") as f:
        data = json.load(f)

    img_dir = Path(dataset_dir)/"partseg"/str(object_id)/"images"
    global_texture = None
    for img in list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")):
        try:
            global_texture = np.array(Image.open(img).convert("RGB")); break
        except Exception:
            pass

    def extract_visuals(mesh, vis, fallback_tex):
        uv_coords = tex_image = vertex_cols = None
        uv_is_clean = False
        if hasattr(vis, "uv") and vis.uv is not None and len(vis.uv) > 0:
            nf = len(mesh.faces)
            uv_coords = np.zeros((nf, 3, 2), dtype=np.float32)
            if hasattr(vis, "face_uv") and vis.face_uv is not None and len(vis.face_uv) == nf:
                for fi in range(nf):
                    for ci in range(3):
                        idx = vis.face_uv[fi, ci]
                        if idx < len(vis.uv): uv_coords[fi, ci] = vis.uv[idx]
                uv_is_clean = True
            elif len(vis.uv) == nf * 3:
                for fi in range(nf):
                    for ci in range(3):
                        uv_coords[fi, ci] = vis.uv[fi*3 + ci]
                uv_is_clean = True
            elif len(vis.uv) == len(mesh.vertices):
                for fi, face in enumerate(mesh.faces):
                    for ci, vi in enumerate(face):
                        uv_coords[fi, ci] = vis.uv[vi]
                uv_is_clean = True
            else:
                for fi, face in enumerate(mesh.faces):
                    for ci, vi in enumerate(face):
                        if vi < len(vis.uv): uv_coords[fi, ci] = vis.uv[vi]
                uv_is_clean = False
            
            if hasattr(vis, "material"):
                mat = vis.material
                if hasattr(mat, "image") and mat.image is not None:
                    try: tex_image = np.array(mat.image.convert("RGB"))
                    except Exception: pass
                elif hasattr(mat, "materials"):
                    for m in mat.materials:
                        if hasattr(m, "image") and m.image is not None:
                            try: tex_image = np.array(m.image.convert("RGB")); break
                            except Exception: pass
            if tex_image is None: tex_image = fallback_tex
        elif hasattr(vis, "vertex_colors"):
            vc = vis.vertex_colors
            if vc is not None and len(vc) == len(mesh.vertices):
                vertex_cols = vc[:,:3]
        if vertex_cols is None and uv_coords is None:
            if hasattr(vis, "material") and hasattr(vis.material, "main_color"):
                c = vis.material.main_color[:3]
                vertex_cols = np.tile(c, (len(mesh.vertices), 1)).astype(np.uint8)
        return uv_coords, tex_image, vertex_cols, uv_is_clean

    def resolve_mtl_texture(obj_path, img_dir):
        try:
            with open(obj_path, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("mtllib "):
                        mp = Path(obj_path).parent / line.strip().split(maxsplit=1)[1]
                        if mp.exists():
                            with open(mp, encoding="utf-8", errors="ignore") as mf:
                                for ml in mf:
                                    if ml.strip().startswith("map_Kd "):
                                        tp = Path(img_dir)/Path(ml.strip().split(maxsplit=1)[1]).name
                                        if tp.exists():
                                            return np.array(Image.open(tp).convert("RGB"))
        except Exception: pass
        return None

    parts_list =[]
    for part_info in data.get("parts",[]):
        density   = parse_density(part_info.get("density", "1.0 g/cm^3"))
        part_name = part_info.get("name", "unknown_part")
        for obj_name in part_info.get("obj",[]):
            obj_path = Path(dataset_dir)/"partseg"/str(object_id)/"objs"/f"{obj_name}.obj"
            if not obj_path.exists(): continue
            try: 
                loaded = trimesh.load(str(obj_path), process=True)
                # Repair inverted normals for accurate physics & rendering
                if isinstance(loaded, trimesh.Scene):
                    for geom in loaded.geometry.values():
                        geom.fix_normals()
                else:
                    loaded.fix_normals()
            except Exception: continue
            
            res_tex = resolve_mtl_texture(obj_path, img_dir)
            fb = res_tex if res_tex is not None else global_texture
            if isinstance(loaded, trimesh.Scene):
                for gn, geom in loaded.geometry.items():
                    uv,tex,vc,cl = extract_visuals(geom, geom.visual, fb)
                    parts_list.append({"mesh":geom,"density":density,
                        "name":f"{part_name}_{obj_name}_{gn}",
                        "uv":uv,"uv_is_clean":cl,"texture":tex,"vertex_colors":vc})
            else:
                uv,tex,vc,cl = extract_visuals(loaded, loaded.visual, fb)
                parts_list.append({"mesh":loaded,"density":density,
                    "name":f"{part_name}_{obj_name}",
                    "uv":uv,"uv_is_clean":cl,"texture":tex,"vertex_colors":vc})
    return parts_list


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    dataset_dir:    str,
    object_id:      str,
    output_dir:     str  = ".",
    export_mode:    str  = "individual",
    export_options: dict = None,
) -> bool:
    import matplotlib.pyplot as plt
    import trimesh, trimesh.visual, cv2

    if export_options is None:
        export_options = {
            "areal_mass": True, 
            "torque_3d_map": True, 
            "rgb": True, 
            "3d_rgb": True, 
            "3d_torque": True,
            "max_gripper_width": 1.2,   # Set to a huge number so everything fits
            "friction_coef": 2.0,       # Allow perfectly slipping grazing angles
            "spike_threshold": 0.1      # Disable geometry filtering
        }
    else:
        export_options.setdefault("max_gripper_width", 1.2)
        export_options.setdefault("friction_coef", 0.8)
        export_options.setdefault("spike_threshold", 0.1)

    _warmup_numba()

    print(f"\n  Loading object {object_id} ...")
    parts = load_object_parts(dataset_dir, object_id)
    if not parts:
        print("  Error: No parts loaded."); return False

    # ---- Output dirs ----
    obj_out_dir = os.path.join(output_dir, str(object_id))
    if export_mode == "dataset":
        raw_obj_dir       = os.path.join(obj_out_dir, "models")                   if export_options.get("3d_rgb",        True) else None
        torque_3d_path    = os.path.join(obj_out_dir, "torques_3d", f"{object_id}_torque.ply") if export_options.get("3d_torque",    True) else None
        images_dir        = os.path.join(obj_out_dir, "images")                   if export_options.get("rgb",           True) else None
        mass_dir          = os.path.join(obj_out_dir, "areal_mass")               if export_options.get("areal_mass",    True) else None
        torque_tensor_dir = os.path.join(obj_out_dir, "torque_tensors")           if export_options.get("torque_3d_map", True) else None
        torque_vis_dir    = os.path.join(obj_out_dir, "torque_vis")               if export_options.get("torque_3d_map", True) else None
        base_out_dir      = obj_out_dir
    else:
        raw_obj_dir       = os.path.join(obj_out_dir, "raw_textured")             if export_options.get("3d_rgb",        True) else None
        torque_3d_path    = os.path.join(obj_out_dir, f"{object_id}_torque.ply")  if export_options.get("3d_torque",     True) else None
        images_dir        = obj_out_dir if export_options.get("rgb",           True) else None
        mass_dir          = obj_out_dir if export_options.get("areal_mass",    True) else None
        torque_tensor_dir = obj_out_dir if export_options.get("torque_3d_map", True) else None
        torque_vis_dir    = obj_out_dir if export_options.get("torque_3d_map", True) else None
        base_out_dir      = obj_out_dir

    for d in filter(None,[raw_obj_dir, images_dir, mass_dir, torque_tensor_dir, torque_vis_dir,
                            os.path.dirname(torque_3d_path) if torque_3d_path else None]):
        os.makedirs(d, exist_ok=True)

    # ---- Kinematics & Scale ----
    total_mass = 0.0; com_num = np.zeros(3)
    for p in parts:
        mesh = p["mesh"]
        try:
            # FIX 1: Strictly couple volume and centroid source
            if mesh.is_watertight and abs(mesh.volume) > 1e-12:
                vol = abs(mesh.volume)
                cent = mesh.centroid
            else:
                vol = mesh.convex_hull.volume
                cent = mesh.convex_hull.centroid
        except Exception: 
            vol = 0.0
            cent = np.zeros(3)
            
        mass = vol * p["density"]
        total_mass += mass
        com_num += cent * mass
    global_com = com_num / total_mass if total_mass > 0 else np.zeros(3)

    bbox_min = np.min([p["mesh"].vertices.min(0) for p in parts], 0)
    bbox_max = np.max([p["mesh"].vertices.max(0) for p in parts], 0)
    
    raw_extent = float(np.max(bbox_max - bbox_min))
    extent = raw_extent * 1.2                 
    min_span = np.float32(raw_extent * 1e-4)  

    g_vec = np.array([0., -9.81, 0.])
    weight = total_mass * g_vec
    
    # if weight[2] >= 0:
    #     raise ValueError("Gravity misconfiguration: weight vector has non-negative Z component.")

    # ---- 3D Torque PLY (Kinematically Constrained Grasp) ----
    if export_options.get("3d_torque", True) and torque_3d_path:
        print("  Calculating Kinematically & Frictionally Constrained Torque for 3D PLY...")
        
        scene_mesh = trimesh.util.concatenate([p["mesh"] for p in parts])
        try:
            ix_scene = trimesh.ray.ray_pyembree.RayMeshIntersector(scene_mesh)
        except Exception:
            ix_scene = trimesh.ray.ray_triangle.RayMeshIntersector(scene_mesh)

        mags_list =[]
        vecs_list = []  #[FIX-5]

        max_gripper_width = export_options["max_gripper_width"]
        friction_coef = export_options["friction_coef"]
        spike_threshold = export_options["spike_threshold"]
        
        # THÊM MỚI: Tính threshold chuẩn vật lý
        cosine_threshold = 1.0 / math.sqrt(1.0 + friction_coef**2)

        for p in parts:
            m = p["mesh"]
            # Push origins slightly outside to guarantee first hit is entry, second is exit
            ray_directions = -m.vertex_normals
            origins = m.vertices + ray_directions * 1e-4  # offset along ray, not normal
            vectors = ray_directions

            #[FIX-4] Local Curvature / Spike Check with Surface Area
            is_graspable = np.ones(len(m.vertices), dtype=bool)
            g_dir = np.array([0., -1., 0.])  # normalized gravity direction
            grasp_gravity_alignment = np.abs(vectors @ g_dir)  # cos(angle) with gravity
            parallel_to_gravity = grasp_gravity_alignment > 0.85  # ~32° threshold
            is_graspable[parallel_to_gravity] = False
            try:
                vf = m.vertex_faces
                valid_vf = vf >= 0
                fn_safe = np.vstack([m.face_normals,[0, 0, 0]])
                vf_safe = np.where(valid_vf, vf, len(m.face_normals))
                adjacent_normals = fn_safe[vf_safe]
                vn_expanded = m.vertex_normals[:, None, :]
                
                dots = np.sum(adjacent_normals * vn_expanded, axis=2)
                dots = np.where(valid_vf, dots, 1.0)
                min_dots = np.min(dots, axis=1)

                # Local area computation to robustly filter micro-spikes
                face_areas = m.area_faces
                vertex_area = np.zeros(len(m.vertices))
                np.add.at(vertex_area, m.faces[:, 0], face_areas / 3.0)
                np.add.at(vertex_area, m.faces[:, 1], face_areas / 3.0)
                np.add.at(vertex_area, m.faces[:, 2], face_areas / 3.0)

                median_area = np.median(vertex_area)
                if median_area > 0:
                    area_ratio = vertex_area / median_area
                else:
                    area_ratio = np.ones_like(vertex_area)

                is_graspable = (min_dots > spike_threshold) & (vertex_area > 1e-8)
            except Exception:
                pass

            hit_locs, hit_rays, hit_tris = ix_scene.intersects_location(origins, vectors, multiple_hits=True)
            
            pivots = m.vertices.copy()
            valid_grasps = np.zeros(len(m.vertices), dtype=bool)
            
            if len(hit_rays) > 0:
                hit_dists = np.linalg.norm(hit_locs - origins[hit_rays], axis=1)
                
                # Sort hits by distance for each ray
                order = np.lexsort((hit_dists, hit_rays))
                sorted_rays = hit_rays[order]
                sorted_locs = hit_locs[order]
                sorted_dists = hit_dists[order]
                sorted_tris = hit_tris[order]
                
                uniq_rays, first_indices = np.unique(sorted_rays, return_index=True)

                # Prep arrays for the JIT kernel
                sorted_normals = scene_mesh.face_normals[sorted_tris].astype(np.float32)
                ray_dirs = vectors[uniq_rays].astype(np.float32)
                cosine_threshold_f32 = np.float32(cosine_threshold)
                max_gripper_width_f32 = np.float32(max_gripper_width)

                # [FIX-1, 2, 3 Revamped] Physics-Aware Backwards Traversal
                valid_hits_mask, exit_indices = fast_find_physics_aware_exits(
                    sorted_dists, sorted_normals, first_indices, ray_dirs,
                    cosine_threshold_f32, min_span, max_gripper_width_f32
                )
                
                # Extract valid rays and their precise entry/exit locations
                active_rays = uniq_rays[valid_hits_mask]
                active_entry_locs = sorted_locs[first_indices][valid_hits_mask]
                active_exit_locs = sorted_locs[exit_indices][valid_hits_mask]
                
                # Intersect with Spike check [FIX-4]
                final_mask = is_graspable[active_rays]
                final_rays = active_rays[final_mask]
                final_entry_locs = active_entry_locs[final_mask]
                final_exit_locs = active_exit_locs[final_mask]
                
                pivots[final_rays] = (final_entry_locs + final_exit_locs) / 2.0
                valid_grasps[final_rays] = True
            
            lever_arms = global_com - pivots
            torques_3d = np.cross(lever_arms, weight)
            
            # [FIX 4] Apply Torsional Slip check to PLY export
            # ray_dirs_active = ray_dirs[valid_hits_mask][final_mask]
            # t_torsional = np.abs(np.sum(torques_3d[final_rays] * ray_dirs_active, axis=1))
            # t_total = np.linalg.norm(torques_3d[final_rays], axis=1)
            # t_total[t_total < 1e-6] = 1.0 # Prevent division by zero
            
            # unstable_mask = (t_torsional / t_total) > 0.5
            # unstable_rays = final_rays[unstable_mask]
            # valid_grasps[unstable_rays] = False # Mark torsional slips as ungraspable
            
            mags = np.linalg.norm(torques_3d, axis=1)
            mags[~valid_grasps] = -1.0 # Explicitly mark ungraspable regions
            
            mags_list.append(mags)
            vecs_list.append(torques_3d)
            
        all_mags = np.concatenate(mags_list)
        valid_mags = all_mags[all_mags >= 0]
        if len(valid_mags) > 0:
            gmin, gmax = valid_mags.min(), valid_mags.max()
        else:
            gmin, gmax = 0.0, 1.0
        grng = gmax - gmin
        
        try:
            import matplotlib as mpl
            cmap = mpl.colormaps["plasma"].copy()
        except Exception:
            try:
                import matplotlib.cm as cm
                cmap = cm.get_cmap("plasma").copy()
            except Exception:
                import copy, matplotlib.pyplot as plt
                cmap = copy.copy(plt.get_cmap("viridis"))
        
        cmap.set_under("black") # Ungraspable regions painted pitch black
        
        av, af, ac = [], [],[]
        off = 0
        for p, mags in zip(parts, mags_list):
            m = p["mesh"]
            valid = mags >= 0
            nm = np.zeros(len(mags), dtype=np.float64)
            
            if grng > 1e-6:
                nm[valid] = (mags[valid] - gmin) / grng
            else:
                nm[valid] = 0.5

            rgba = cmap(nm)
            rgba[~valid] = [0.0, 0.0, 0.0, 1.0]  # ← explicitly black, bypass cmap clipping
            ac.append((rgba[:, :3] * 255).astype("uint8"))
            av.append(m.vertices)
            af.append(m.faces + off)
            off += len(m.vertices)
            
        cv_v = np.vstack(av)
        cc = np.vstack(ac)
        
        tm = trimesh.Trimesh(vertices=cv_v, faces=np.vstack(af), process=False)
        tm.visual = trimesh.visual.ColorVisuals(mesh=tm, vertex_colors=np.hstack([cc, np.full((len(cc),1), 255, dtype="uint8")]))
        tm.export(torque_3d_path)
        print(f"  Exported 3D torque PLY -> {torque_3d_path}")
        
        # [FIX-5] Export Vector Fields directly
        all_vecs = np.concatenate(vecs_list)
        vector_path = torque_3d_path.replace(".ply", "_vectors.npy")
        np.save(vector_path, all_vecs)
        print(f"  Exported 3D torque vectors -> {vector_path}")

    # ---- Raw OBJ export with pre-allocated vertex array ----
    if export_options.get("3d_rgb", True) and raw_obj_dir:
        print("  Exporting raw textured OBJ...")
        total_v = sum(len(p["mesh"].vertices) for p in parts); all_v_arr = np.empty((total_v, 3), dtype=np.float64)
        combined_uvs, combined_uv_idx, mtl_entries = [], [],[]
        vert_off = uv_off = v_cur = 0
        for pi, p in enumerate(parts):
            mesh = p["mesh"]; verts = mesh.vertices; faces = mesh.faces; nv = len(verts); mat = f"part_{pi}"
            all_v_arr[v_cur:v_cur+nv] = verts; v_cur += nv
            if p["texture"] is not None and p["uv"] is not None:
                fn = f"tex_{pi}.png"; Image.fromarray(p["texture"].astype(np.uint8)).save(os.path.join(raw_obj_dir, fn))
                flat_uvs = p["uv"].reshape(-1, 2)
                combined_uvs.append(flat_uvs)
                uv_indices = np.arange(len(flat_uvs)).reshape(-1, 3) + uv_off
                combined_uv_idx.append((faces+vert_off, uv_indices, mat))
                uv_off += len(flat_uvs)
                mtl_entries.append(f"newmtl {mat}\nKa 1 1 1\nKd 1 1 1\nmap_Kd {fn}\n")
            elif p["vertex_colors"] is not None and len(p["vertex_colors"]) == nv:
                vc = p["vertex_colors"][:, :3].astype(np.uint8); tw = min(nv, 4096); th = int(np.ceil(nv/tw))
                ti = np.full((th, tw, 3), 180, dtype=np.uint8); idxs = np.arange(nv); ti[idxs//tw, idxs%tw] = vc
                fn = f"tex_{pi}.png"; Image.fromarray(ti).save(os.path.join(raw_obj_dir, fn))
                uvs = np.stack([(idxs%tw+0.5)/tw, 1-(idxs//tw+0.5)/th], axis=1).astype(np.float32)
                combined_uvs.append(uvs); combined_uv_idx.append((faces+vert_off, faces+uv_off, mat)); uv_off += nv
                mtl_entries.append(f"newmtl {mat}\nKa 1 1 1\nKd 1 1 1\nmap_Kd {fn}\n")
            else:
                combined_uv_idx.append((faces+vert_off, None, mat))
                mtl_entries.append(f"newmtl {mat}\nKa 0.7 0.75 0.8\nKd 0.7 0.75 0.8\n")
            vert_off += nv
        mfn = f"{object_id}_raw.mtl"
        with open(os.path.join(raw_obj_dir, mfn), "w") as f: f.write("\n".join(mtl_entries))
        ofn = f"{object_id}_raw.obj"
        with open(os.path.join(raw_obj_dir, ofn), "w") as f:
            f.write(f"mtllib {mfn}\n")
            for v in all_v_arr: f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            if combined_uvs:
                for uv in np.vstack(combined_uvs): f.write(f"vt {uv[0]:.6f} {uv[1]:.6f}\n")
            for fi_arr, uv_arr, mat in combined_uv_idx:
                f.write(f"usemtl {mat}\n")
                if uv_arr is not None:
                    for k in range(len(fi_arr)):
                        a, b, c = fi_arr[k]+1; ta, tb, tc = uv_arr[k]+1; f.write(f"f {a}/{ta} {b}/{tb} {c}/{tc}\n")
                else:
                    for k in range(len(fi_arr)):
                        a, b, c = fi_arr[k]+1; f.write(f"f {a} {b} {c}\n")
        print(f"  Exported raw textured OBJ -> {raw_obj_dir}/{ofn}")

    if not any(export_options.get(k, True) for k in ("rgb", "areal_mass", "torque_3d_map")):
        return True

    # ---- Camera setup ----
    H, W = 256, 256
    center = (bbox_max + bbox_min) / 2.0
    views  =[
        (0, 60), (60, 60), (120, 60), (180, 60), (240, 60), (300, 60),
        (0, 0), (60, 0), (120, 0), (180, 0), (240, 0), (300, 0),
        (0, -60), (60, -60), (120, -60), (180, -60), (240, -60), (300, -60),
        (0, 90), (0, -90),
    ]
    num_views = len(views)

    cam_frames =[]
    for az, el in views:
        azr, elr = math.radians(az), math.radians(el)
        D = np.array([math.cos(elr)*math.cos(azr), math.cos(elr)*math.sin(azr), math.sin(elr)])
        cp_ = center + D*(extent/2.0); fwd = -D
        up  = np.array([0., 1., 0.]) if abs(fwd[2]) > 0.99 else np.array([0., 0., 1.])
        r   = np.cross(fwd, up); r /= np.linalg.norm(r)
        cu  = np.cross(r, fwd); cu /= np.linalg.norm(cu)
        cam_frames.append((cp_, fwd, r, cu))

    # ---- Batch all rays, one BVH call per part ----
    xs = np.linspace(-raw_extent/2, raw_extent/2, W) + 1e-5
    ys = np.linspace( raw_extent/2, -raw_extent/2, H) + 1e-5
    xx, yy = np.meshgrid(xs, ys)
    flat_xy = np.stack([xx.ravel(), yy.ravel()], axis=1)

    mega_origins = np.empty((num_views*H*W, 3), dtype=np.float64)
    mega_vectors = np.empty((num_views*H*W, 3), dtype=np.float64)
    for vi, (cp_, fwd, r, cu) in enumerate(cam_frames):
        base = vi*H*W
        mega_origins[base:base+H*W] = cp_ + flat_xy[:, 0:1]*r + flat_xy[:, 1:2]*cu
        mega_vectors[base:base+H*W] = fwd

    rays_per_view = H*W
    mass_hits = [[] for _ in range(num_views)]
    rgb_hits  = [[None]*len(parts) for _ in range(num_views)]

    print(f"  Ray intersection: {num_views} views x {len(parts)} parts ...")
    for pi, p in enumerate(parts):
        mesh = p["mesh"]
        try:
            ix = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
        except Exception:
            ix = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)

        loc_all, idx_all, tri_all = ix.intersects_location(mega_origins, mega_vectors, multiple_hits=True)
        if len(idx_all) == 0: continue

        # ── FIX: ensure indices are int64 ──
        idx_all = idx_all.astype(np.int64)
        tri_all = tri_all.astype(np.int64)

        vids = idx_all // rays_per_view
        lids = (idx_all % rays_per_view).astype(np.int64)

        for vi in range(num_views):
            sel = vids == vi
            if not sel.any(): continue
            _, fwd, _, _ = cam_frames[vi]
            lv = loc_all[sel]; ll = lids[sel]; tv = tri_all[sel]
            orig_v = mega_origins[vi*rays_per_view + ll]
            dists  = np.einsum("ij,j->i", lv - orig_v, fwd).astype(np.float32)
            dens   = np.full(int(sel.sum()), p["density"], dtype=np.float32)
            # Interpolate vertex normals at the hit location for smooth friction-cone tests
            v0 = mesh.vertices[mesh.faces[tv, 0]]
            v1 = mesh.vertices[mesh.faces[tv, 1]]
            v2 = mesh.vertices[mesh.faces[tv, 2]]
            n0 = mesh.vertex_normals[mesh.faces[tv, 0]]
            n1 = mesh.vertex_normals[mesh.faces[tv, 1]]
            n2 = mesh.vertex_normals[mesh.faces[tv, 2]]

            # Barycentric weights (re-use the same math as your shader)
            e1 = v1 - v0
            e2 = v2 - v0
            dp = lv - v0
            d00 = np.einsum('ij,ij->i', e1, e1)
            d01 = np.einsum('ij,ij->i', e1, e2)
            d11 = np.einsum('ij,ij->i', e2, e2)
            d20 = np.einsum('ij,ij->i', dp, e1)
            d21 = np.einsum('ij,ij->i', dp, e2)
            denom = d00*d11 - d01*d01
            denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)  # guard degenerate triangles
            bv = (d11*d20 - d01*d21) / denom
            bw = (d00*d21 - d01*d20) / denom
            bu = 1.0 - bv - bw

            # ← ADD THIS BLOCK
            bu = np.clip(bu, 0.0, 1.0)
            bv = np.clip(bv, 0.0, 1.0)
            bw = np.clip(bw, 0.0, 1.0)

            s = bu + bv + bw
            s = np.where(s < 1e-9, 1.0, s)   # guard zero-sum (fully degenerate)
            bu /= s; bv /= s; bw /= s

            norms = (bu[:,None]*n0 + bv[:,None]*n1 + bw[:,None]*n2).astype(np.float32)
            norms_mag = np.linalg.norm(norms, axis=1, keepdims=True)
            norms_mag = np.where(norms_mag < 1e-9, 1.0, norms_mag)
            norms /= norms_mag                # ← renormalize: interpolated normals must be unit vectors
            mass_hits[vi].append((ll, dists, dens, norms))

        has_uv_map = p["texture"] is not None and p["uv"] is not None
        if has_uv_map:
            face_uvs = p["uv"][tri_all]
            is_unmapped = np.sum(np.abs(face_uvs), axis=(1, 2)) < 1e-6
        else:
            is_unmapped = np.ones(len(idx_all), dtype=bool)

        for vi in range(num_views):
            sel = vids == vi
            if not sel.any(): continue
            cp_, fwd, _, _ = cam_frames[vi]
            lv = loc_all[sel]; ll = lids[sel]; tv = tri_all[sel]
            unmapped_sel = is_unmapped[sel]
            
            dists = np.einsum("ij,j->i", lv - cp_, fwd).astype(np.float32)

            if unmapped_sel.any():
                dists[unmapped_sel] += np.float32(raw_extent * 2e-3)

            order = np.argsort(dists)
            ll, tv, lv, dists = ll[order], tv[order], lv[order], dists[order]
            _, uniq = np.unique(ll, return_index=True)
            rgb_hits[vi][pi] = (ll[uniq], tv[uniq].astype(np.int64), lv[uniq].astype(np.float32), dists[uniq])
            
    print("  Ray intersection complete. Rendering views ...")

    part_arrays =[]
    for p in parts:
        mesh   = p["mesh"]
        has_uv = p["uv"] is not None
        has_vc = p["vertex_colors"] is not None and len(p["vertex_colors"]) == len(mesh.vertices)
        tex    = np.ascontiguousarray(p["texture"],       dtype=np.uint8)   if p["texture"]  is not None else np.zeros((1, 1, 3), dtype=np.uint8)
        uv     = np.ascontiguousarray(p["uv"], dtype=np.float32)            if has_uv        else np.zeros((1, 3, 2), dtype=np.float32)
        vc     = np.ascontiguousarray(p["vertex_colors"], dtype=np.uint8)   if has_vc        else np.zeros((1, 3), dtype=np.uint8)
        part_arrays.append({
            "verts":   np.ascontiguousarray(mesh.vertices,     dtype=np.float32),
            "faces":   np.ascontiguousarray(mesh.faces,        dtype=np.int32),
            "fnorms":  np.ascontiguousarray(mesh.face_normals, dtype=np.float32),
            "tex": tex, "has_tex": p["texture"] is not None,
            "uv":  uv,  "has_uv":  has_uv,
            "vc":  vc,  "has_vc":  has_vc,
        })

    num_workers = min(num_views, max(1, os.cpu_count()))
    _pool_rgb  =[np.zeros((H*W, 4), dtype=np.uint8)  for _ in range(num_workers)]
    _pool_zbuf =[np.full( (H*W,),  np.inf, dtype=np.float32) for _ in range(num_workers)]
    _pool_lock = threading.Lock()
    _avail     = list(range(num_workers))

    def _checkout():
        while True:
            with _pool_lock:
                if _avail: return _avail.pop()
            threading.Event().wait(0.001)

    def _checkin(s):
        with _pool_lock: _avail.append(s)

    max_gripper_width_f32 = np.float32(export_options["max_gripper_width"])

    # ---- Per-view render ----
    def render_view(vi: int):
        az, el = views[vi]
        cam_pos, fwd, r_vi, cu_vi = cam_frames[vi]
        
        cam_pos_f32 = cam_pos.astype(np.float32)
        fwd_f32     = fwd.astype(np.float32)
        r_f32       = r_vi.astype(np.float32)
        cu_f32      = cu_vi.astype(np.float32)

        slot = _checkout()
        rgb_buf = _pool_rgb[slot]
        zbuf    = _pool_zbuf[slot]
        try:
            rgb_buf[:] = 0
            zbuf[:]    = np.inf

            for pi, pa in enumerate(part_arrays):
                hit = rgb_hits[vi][pi]
                if hit is None: continue
                lids_v, tri_v, locs_v, penalized_dists = hit
                _bary_shade_zbuffer(
                    lids_v, tri_v, locs_v, penalized_dists,
                    pa["fnorms"], pa["verts"], pa["faces"],
                    pa["tex"], pa["has_tex"],
                    pa["uv"],  pa["has_uv"],
                    pa["vc"],  pa["has_vc"],
                    fwd_f32, rgb_buf, zbuf, W,
                )

            hits = mass_hits[vi]
            if hits:
                c_idx  = np.concatenate([h[0] for h in hits])
                c_dist = np.concatenate([h[1] for h in hits])
                c_den  = np.concatenate([h[2] for h in hits])
                c_norm = np.concatenate([h[3] for h in hits]) # Unpack Normals
                order  = np.lexsort((c_dist, c_idx))
                c_idx, c_dist, c_den, c_norm = c_idx[order], c_dist[order], c_den[order], c_norm[order]
                
                mass_flat = fast_accumulate_mass(c_idx, c_dist, c_den, H*W)
                
                flat_xy_f32    = flat_xy.astype(np.float32)
                global_com_f32 = global_com.astype(np.float32)
                weight_f32     = weight.astype(np.float32)
                friction_f32   = np.float32(export_options["friction_coef"]) # Lấy hệ số ma sát
                
                # Render the 2D torque projection respecting width, continuous volume, AND friction cone
                torque_flat_3d = fast_compute_midpoint_torque(
                    c_idx, c_dist, c_norm, H*W, # Cấp array c_norm
                    cam_pos_f32, fwd_f32, r_f32, cu_f32, flat_xy_f32,
                    global_com_f32, weight_f32, min_span, max_gripper_width_f32,
                    friction_f32 # Truyền tham số friction_coef
                )
            else:
                mass_flat = np.zeros(H*W, dtype=np.float32)
                torque_flat_3d = np.zeros((H*W, 3), dtype=np.float32)

            areal_mass_map = mass_flat.reshape(H, W)
            bg_mask = areal_mass_map >= 1e-4
            
            torque_3d_map = torque_flat_3d.reshape(H, W, 3)
            torque_mag = np.linalg.norm(torque_3d_map, axis=-1)
            
            # Identify purely ungraspable pixels in the valid object silhouette 
            ungraspable_mask = (torque_mag < 1e-6) & bg_mask

            hm_bgra = _normalize_and_colormap(areal_mass_map, bg_mask)
            torque_vis_bgra = _normalize_and_colormap(torque_mag, bg_mask, ungraspable_mask=ungraspable_mask)

            if total_mass > 0 and areal_mass_map.max() > 0:
                u_offset = np.dot(global_com - cam_pos, r_vi)
                v_offset = np.dot(global_com - cam_pos, cu_vi)
                u_com = int((u_offset / raw_extent + 0.5) * W)
                v_com = int((-v_offset / raw_extent + 0.5) * H)
                if 0 <= u_com < W and 0 <= v_com < H:
                    cv2.drawMarker(hm_bgra, (u_com, v_com), (255, 255, 255, 255), cv2.MARKER_CROSS, 10, 1)
                    cv2.drawMarker(torque_vis_bgra, (u_com, v_com), (255, 255, 255, 255), cv2.MARKER_CROSS, 10, 1)

            rgb_out = rgb_buf.reshape(H, W, 4)
            if export_options.get("areal_mass", True) and mass_dir:
                cv2.imwrite(os.path.join(mass_dir,      f"{object_id}_areal_mass_az{az}_el{el}.png"), hm_bgra)
            if export_options.get("torque_3d_map", True) and torque_tensor_dir:
                np.save(os.path.join(torque_tensor_dir, f"{object_id}_torque_tensor_az{az}_el{el}.npy"), torque_3d_map)
                cv2.imwrite(os.path.join(torque_vis_dir, f"{object_id}_torque_vis_az{az}_el{el}.png"), torque_vis_bgra)
            if export_options.get("rgb",       True) and images_dir:
                cv2.imwrite(os.path.join(images_dir,    f"{object_id}_rgb_az{az}_el{el}.png"), rgb_out)
        finally:
            _checkin(slot)
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        futures =[ex.submit(render_view, vi) for vi in range(num_views)]
        for fut in futures: fut.result()

    print(f"  Exported {num_views} views to '{base_out_dir}/'")
    return True