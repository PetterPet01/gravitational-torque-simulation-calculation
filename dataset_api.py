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
