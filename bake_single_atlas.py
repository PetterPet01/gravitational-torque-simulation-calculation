import trimesh
import numpy as np
from PIL import Image
from pathlib import Path

OBJ_DIR = Path("/home/pet/Projects/VinRobotics/Survey_CenterOfGravity_3_29_2026/PhysX_mobility/partseg/4500/objs")
IMG_DIR = OBJ_DIR.parent / "images"
OUT_DIR = OBJ_DIR.parent / "baked"
OUT_DIR.mkdir(exist_ok=True)

def bake_obj(obj_name: str):
    """
    Loads an OBJ with multiple material/texture patches,
    bakes them into a single atlas PNG + new OBJ with remapped UVs.
    """
    scene = trimesh.load(str(OBJ_DIR / f"{obj_name}.obj"), force="scene")

    if isinstance(scene, trimesh.Trimesh):
        # Only one mesh/material — no baking needed, just copy texture
        scene = trimesh.scene.scene.Scene(geometry={obj_name: scene})

    meshes   = list(scene.geometry.values())
    n        = len(meshes)

    # ── 1. Determine atlas layout (row of n patches, each 512×512) ──
    PATCH = 512
    atlas_w = PATCH * n
    atlas_h = PATCH
    atlas   = Image.new("RGB", (atlas_w, atlas_h), (204, 204, 204))

    new_meshes = []
    for i, mesh in enumerate(meshes):
        # Get this submesh's texture if it has one
        if hasattr(mesh.visual, "material") and hasattr(mesh.visual.material, "image") \
                and mesh.visual.material.image is not None:
            patch = mesh.visual.material.image.convert("RGB").resize((PATCH, PATCH))
        else:
            patch = Image.new("RGB", (PATCH, PATCH), (204, 204, 204))

        # Place patch in atlas
        atlas.paste(patch, (i * PATCH, 0))

        # Remap UVs: scale into this patch's column
        # Original UV is in [0,1]×[0,1]; new UV x maps into [i/n, (i+1)/n]
        if hasattr(mesh.visual, "uv") and mesh.visual.uv is not None:
            uv = mesh.visual.uv.copy()
            uv[:, 0] = (uv[:, 0] + i) / n   # remap x into atlas column
            # y stays the same (single row atlas)
            mesh.visual = trimesh.visual.TextureVisuals(uv=uv)

        new_meshes.append(mesh)

    # ── 2. Save atlas ──
    atlas_path = OUT_DIR / f"{obj_name}_atlas.png"
    atlas.save(atlas_path)
    print(f"  Atlas saved: {atlas_path}  ({atlas_w}×{atlas_h})")

    # ── 3. Merge all submeshes into one and assign atlas ──
    merged = trimesh.util.concatenate(new_meshes)
    merged.visual = trimesh.visual.TextureVisuals(
        uv      = merged.visual.uv if hasattr(merged.visual, "uv") else None,
        image   = atlas,
    )

    # ── 4. Export merged OBJ + MTL pointing to atlas ──
    out_obj = OUT_DIR / f"{obj_name}.obj"
    merged.export(str(out_obj))
    print(f"  Baked OBJ:   {out_obj}")

    return str(atlas_path)


for obj_name in ["new-0", "new-1", "new-2"]:
    print(f"\nBaking {obj_name} ...")
    bake_obj(obj_name)