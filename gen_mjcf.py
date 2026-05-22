from pathlib import Path
import json, trimesh
import numpy as np

BASE    = Path("/home/pet/Projects/VinRobotics/Survey_CenterOfGravity_3_29_2026/PhysX_mobility")
OBJ_ID  = "4500"

# def part_inertial(obj_path: str, density_gcc: float):
#     """
#     Returns (mass_kg, com_xyz, inertia_fullinertia_6)
#     density_gcc: density in g/cm^3 (from the JSON)
#     """
#     mesh = trimesh.load(obj_path, force="mesh")

#     # trimesh works in meters if your OBJ is in meters
#     # PhysX-Mobility OBJs are typically in meters already
#     density_kgm3 = density_gcc * 1000.0
#     mesh.density = density_kgm3

#     props   = mesh.mass_properties
#     mass    = props["mass"]                  # kg
#     com     = props["center_mass"]           # [x, y, z] meters
#     inertia = props["inertia"]               # 3x3 matrix, kg·m²

#     # MuJoCo fullinertia = [ixx, iyy, izz, ixy, ixz, iyz]
#     ixx, iyy, izz = inertia[0,0], inertia[1,1], inertia[2,2]
#     ixy, ixz, iyz = inertia[0,1], inertia[0,2], inertia[1,2]

#     return mass, com, [ixx, iyy, izz, ixy, ixz, iyz]

def part_inertial(obj_path: str, density_gcc: float, wall_thickness_m: float = 0.005):
    """
    For thin-walled ceramic objects where convex hull overestimates volume.
    Estimates mass from surface area × wall thickness.
    wall_thickness_m: typical ceramic pot wall ~4-6mm
    """
    # Load original OBJ for surface area (not convex hull)
    mesh = trimesh.load(obj_path, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))

    surface_area_m2 = mesh.area                        # m²
    density_kgm3    = density_gcc * 1000.0             # kg/m³
    mass            = surface_area_m2 * wall_thickness_m * density_kgm3

    # For CoM: use the centroid of the surface (mean of face centroids weighted by area)
    face_centroids  = mesh.triangles_center             # (N, 3)
    face_areas      = mesh.area_faces                   # (N,)
    com             = np.average(face_centroids, axis=0, weights=face_areas)

    # For inertia: treat as shell using surface-sampled point cloud
    # Sample points on surface proportional to area
    n_samples   = 10000
    points, _   = trimesh.sample.sample_surface(mesh, n_samples)
    point_mass  = mass / n_samples

    # Parallel axis theorem: I = sum_i m_i * (|r_i|² δ_jk - r_ij r_ik)
    r       = points - com                              # (N, 3)
    r2      = np.sum(r**2, axis=1)                     # (N,)
    Ixx = point_mass * np.sum(r2 - r[:,0]**2)
    Iyy = point_mass * np.sum(r2 - r[:,1]**2)
    Izz = point_mass * np.sum(r2 - r[:,2]**2)
    Ixy = point_mass * np.sum(-r[:,0] * r[:,1])
    Ixz = point_mass * np.sum(-r[:,0] * r[:,2])
    Iyz = point_mass * np.sum(-r[:,1] * r[:,2])

    return mass, com, [Ixx, Iyy, Izz, Ixy, Ixz, Iyz]


# Example usage
# with open(DATASET_DIR + "finaljson/4500.json") as f:
#     meta = json.load(f)

# for part in meta["parts"]:
#     obj_name  = part["obj"][0]              # e.g. "new-1"
#     density   = float(part["density"].split()[0])   # "2.4 g/cm^3" -> 2.4
#     obj_path  = DATASET_DIR + f"partseg/4500/objs/{obj_name}.obj"

#     mass, com, fi = part_inertial(obj_path, density)
#     print(f"{part['name']:12s}  mass={mass:.4f} kg  com={com}")

def generate_mjcf(json_path, obj_dir, out_xml):
    baked_dir = str((Path(obj_dir).parent / "baked").resolve())

    with open(json_path) as f:
        meta = json.load(f)

    parts     = {p["label"]: p for p in meta["parts"]}
    label_obj = {p["label"]: p["obj"][0] for p in meta["parts"]}

    inertials = {}
    for label, part in parts.items():
        obj_file = label_obj[label]
        obj_path = Path(obj_dir) / f"{obj_file}.obj"
        density  = float(part["density"].split()[0])
        mass, com, fi = part_inertial(str(obj_path), density)
        inertials[label] = (mass, com, fi)

    lines = [
        f'<mujoco model="{meta["object_name"]}">',
        f'  <compiler meshdir="{baked_dir}" texturedir="{baked_dir}"/>',
        '  <option gravity="0 0 -9.81"/>',
        '',
        '  <visual>',
        '    <global offwidth="1920" offheight="1920"/>',
        '  </visual>',
        '',
        '  <asset>',
    ]

    for label, part in parts.items():
        obj = label_obj[label]
        lines.append(f'    <mesh     name="{obj}"     file="{obj}.obj"/>')
        lines.append(f'    <texture  name="tex_{obj}" type="2d" file="{obj}_atlas.png"/>')
        lines.append(f'    <material name="mat_{obj}" texture="tex_{obj}" texuniform="false" specular="0.1" shininess="0.1"/>')

    lines += ['  </asset>', '', '  <worldbody>',
              '    <light name="top"  pos="0 0 1.5" dir="0 0 -1"  diffuse="0.8 0.8 0.8"/>',
              '    <light name="side" pos="1 0 1"   dir="-1 0 -1" diffuse="0.4 0.4 0.4"/>',
              '    <geom name="floor" type="plane" size="1 1 0.1" rgba="0.9 0.9 0.9 1"/>',
              '    <body name="object" pos="0 0 0">']

    for label, part in parts.items():
        obj           = label_obj[label]
        mass, com, fi = inertials[label]
        is_lid        = (label == 0)

        lines.append(f'      <!-- {part["name"]} ({part["material"]}) -->')
        lines.append(f'      <body name="{part["name"]}" pos="0 0 0">')

        if is_lid:
            lines.append(f'        <joint name="joint_lid" type="slide" axis="0 1 0" range="0 0.024"/>')

        lines.append(
            f'        <inertial pos="{com[0]:.6f} {com[1]:.6f} {com[2]:.6f}" '
            f'mass="{mass:.6f}" '
            f'fullinertia="{fi[0]:.8f} {fi[1]:.8f} {fi[2]:.8f} {fi[3]:.8f} {fi[4]:.8f} {fi[5]:.8f}"/>'
        )
        lines.append(
            f'        <geom name="{obj}_vis" type="mesh" mesh="{obj}" '
            f'material="mat_{obj}" contype="0" conaffinity="0"/>'   # material= instead of rgba=
        )
        lines.append(f'      </body>')

    lines += ['    </body>', '  </worldbody>', '</mujoco>']

    Path(out_xml).parent.mkdir(parents=True, exist_ok=True)
    Path(out_xml).write_text('\n'.join(lines))
    print(f"Written: {out_xml}")

with open(BASE / f"finaljson/{OBJ_ID}.json") as f:
    meta = json.load(f)

obj_dir = BASE / f"partseg/{OBJ_ID}/objs"
out_xml = BASE / f"mjcf/{OBJ_ID}/{OBJ_ID}.xml"

xml_path = generate_mjcf(str(BASE / f"finaljson/{OBJ_ID}.json"), obj_dir, out_xml)
