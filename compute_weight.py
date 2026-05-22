import json, trimesh
import numpy as np
from pathlib import Path

DATASET_DIR = "/home/pet/Projects/VinRobotics/Survey_CenterOfGravity_3_29_2026/PhysX_mobility/"

mesh = trimesh.load(DATASET_DIR + "partseg/4500/objs/new-1.obj", force="mesh")
print("Watertight:", mesh.is_watertight)
print("Volume:", mesh.volume)
print("Mass props:", mesh.mass_properties)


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
with open(DATASET_DIR + "finaljson/4500.json") as f:
    meta = json.load(f)

for part in meta["parts"]:
    obj_name  = part["obj"][0]              # e.g. "new-1"
    density   = float(part["density"].split()[0])   # "2.4 g/cm^3" -> 2.4
    obj_path  = DATASET_DIR + f"partseg/4500/objs/{obj_name}.obj"

    mass, com, fi = part_inertial(obj_path, density)
    print(f"{part['name']:12s}  mass={mass:.4f} kg  com={com}")