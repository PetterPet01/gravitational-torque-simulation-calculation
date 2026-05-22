import trimesh
import numpy as np
import matplotlib.pyplot as plt
import cv2

import json
import os

def parse_density(density_str):
    try:
        val = float(density_str.split(' ')[0])
        if "g/cm^3" in density_str:
            return val * 1000.0
        return val
    except Exception:
        return 1000.0

def load_physx_mobility_object(dataset_dir, object_id):
    """
    Loads an object from the PhysX_mobility dataset.
    Parses the JSON to get the exact parts and densities.
    """
    json_path = os.path.join(dataset_dir, "finaljson", f"{object_id}.json")
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    parts_list = []
    
    for part_info in data.get("parts", []):
        density = parse_density(part_info.get("density", "1.0 g/cm^3"))
        name = part_info.get("name", "unknown_part")
        
        for obj_name in part_info.get("obj", []):
            obj_path = os.path.join(dataset_dir, "partseg", str(object_id), "objs", f"{obj_name}.obj")
            
            if os.path.exists(obj_path):
                # load the mesh and ensure it's loaded as a trimesh.Trimesh object
                mesh = trimesh.load(obj_path, force='mesh')
                if isinstance(mesh, trimesh.Scene):
                    # sometimes trimesh loads as a scene, extract geometries
                    meshes = list(mesh.geometry.values())
                    if meshes:
                        mesh = trimesh.util.concatenate(meshes)
                
                parts_list.append({
                    "mesh": mesh,
                    "density": density,
                    "name": f"{name}_{obj_name}"
                })
            else:
                print(f"Warning: {obj_path} not found.")
                
    return parts_list

def compute_global_kinematics(parts):
    """Calculates Total Mass and Center of Mass (CoM) for the entire object."""
    total_mass = 0.0
    com_numerator = np.zeros(3)
    
    for part in parts:
        mesh = part["mesh"]
        # Use convex_hull volume since OBJ meshes are often not watertight
        try:
            volume = mesh.convex_hull.volume
        except Exception:
            volume = abs(mesh.volume) if mesh.volume else 0.0
            
        # volume is in m^3, density in kg/m^3
        part_mass = volume * part["density"]
        
        # Use centroid (average of vertices) — works for any mesh
        # center_mass requires watertight mesh, returns origin otherwise
        part_com = mesh.centroid
            
        total_mass += part_mass
        com_numerator += part_com * part_mass
        
    global_com = com_numerator / total_mass if total_mass > 0 else np.zeros(3)
    return total_mass, global_com

def export_raw_mesh(parts, filename="3D_Object.ply"):
    """Exports the combined raw mesh as a PLY file without any heatmap coloring."""
    combined_mesh = trimesh.util.concatenate([p["mesh"] for p in parts])
    combined_mesh.export(filename)
    print(f"Exported raw 3D object to {filename}")

def generate_3d_torque_map(parts, total_mass, global_com):
    """
    Implements Phase 5 from PhysTorque-Net:
    tau(v_j) = L_j x (M * g)
    """
    g = np.array([0, 0, -9.81]) # Gravity vector
    weight_vector = total_mass * g

    all_vertices = []
    all_faces = []
    all_colors = []
    vertex_offset = 0

    for part in parts:
        mesh = part["mesh"]
        vertices = mesh.vertices

        # Lever arm L_j = CoM - v_j
        L_j = global_com - vertices

        # Cross product: tau = L x W
        torques = np.cross(L_j, weight_vector)

        # Magnitude of torque ||tau||
        torque_magnitudes = np.linalg.norm(torques, axis=1)

        # Normalize for visualization (0 to 1)
        torque_range = np.max(torque_magnitudes) - np.min(torque_magnitudes)
        if torque_range < 1e-6:
            torque_norm = np.zeros_like(torque_magnitudes)
        else:
            torque_norm = (torque_magnitudes - np.min(torque_magnitudes)) / torque_range

        # Apply Colormap (Blue = Low Torque, Red = High Torque)
        cmap = plt.get_cmap('jet')
        vertex_colors = (cmap(torque_norm)[:, :3] * 255).astype(np.uint8)

        all_vertices.append(vertices)
        all_faces.append(mesh.faces + vertex_offset)
        all_colors.append(vertex_colors)
        vertex_offset += len(vertices)

    # Manually build combined mesh so vertex colors are NOT dropped
    combined_vertices = np.vstack(all_vertices)
    combined_faces = np.vstack(all_faces)
    combined_colors = np.vstack(all_colors)  # shape (N, 3), uint8

    combined_mesh = trimesh.Trimesh(
        vertices=combined_vertices,
        faces=combined_faces,
        process=False,
    )
    # Assign colors with alpha channel (required by trimesh's VertexColor visual)
    alpha = np.full((len(combined_colors), 1), 255, dtype=np.uint8)
    combined_mesh.visual = trimesh.visual.ColorVisuals(
        mesh=combined_mesh,
        vertex_colors=np.hstack([combined_colors, alpha])
    )

    combined_mesh.export("3D_Torque_Sensitivity_Map.ply")
    print("Exported 3D Torque Map to 3D_Torque_Sensitivity_Map.ply")

def generate_2d_areal_mass_heatmap(parts, resolution=(256, 256), fov=(60, 60)):
    """
    Implements Phase 1 (Ray-Casting Ground Truth) from ArealMass-Net:
    M_GT(u,v) = Sum( d_k * rho_k )
    """
    scene = trimesh.Scene([p["mesh"] for p in parts])
    scene.camera.resolution = resolution
    scene.camera.fov = fov
    
    # Generate ray origins and directions for every pixel
    origins, vectors, pixels = scene.camera_rays()
    
    # Initialize the 2D Areal Mass canvas (kg/m^2)
    areal_mass_map = np.zeros(resolution)
    
    for part in parts:
        mesh = part["mesh"]
        density = part["density"]
        
        # Ray casting
        # ray_intersector uses pyembree under the hood for massive speedup
        intersector = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
        
        # locations: 3D hit coordinates
        # index_ray: which pixel ray caused the hit
        locations, index_ray, _ = intersector.intersects_location(origins, vectors)
        
        # Calculate thickness inside the mesh (d_k)
        # A closed mesh will have 2 hits (entry and exit) per ray
        ray_hits = {}
        for loc, ray_idx in zip(locations, index_ray):
            if ray_idx not in ray_hits:
                ray_hits[ray_idx] = []
            ray_hits[ray_idx].append(loc)
            
        for ray_idx, hits in ray_hits.items():
            if len(hits) % 2 == 0: # Ensure valid entry/exit pairs
                hits = sorted(hits, key=lambda p: np.linalg.norm(p - origins[ray_idx]))
                
                thickness = 0
                for i in range(0, len(hits), 2):
                    entry_pt = hits[i]
                    exit_pt = hits[i+1]
                    thickness += np.linalg.norm(exit_pt - entry_pt) # d_k in meters
                
                # Areal Mass = thickness (m) * density (kg/m^3) -> kg/m^2
                pixel_u, pixel_v = pixels[ray_idx]
                areal_mass_map[pixel_v, pixel_u] += thickness * density

    # Normalize heatmap for image saving
    normalized_map = cv2.normalize(areal_mass_map, None, 0, 255, cv2.NORM_MINMAX)
    heatmap_colored = cv2.applyColorMap(normalized_map.astype(np.uint8), cv2.COLORMAP_TURBO)
    
    cv2.imwrite("2D_Areal_Mass_Heatmap.png", heatmap_colored)
    print("Exported 2D Areal Mass Heatmap to 2D_Areal_Mass_Heatmap.png")

# --- Execute Pipeline ---
DATASET_DIR = "/home/pet/Projects/VinRobotics/Survey_CenterOfGravity_3_29_2026/PhysX_mobility"
OBJECT_ID = "103917" # Example object from the dataset

parts = load_physx_mobility_object(DATASET_DIR, OBJECT_ID)
if parts:
    total_mass, global_com = compute_global_kinematics(parts)

    print(f"Object Kinematics -> Total Mass: {total_mass:.2f} kg, CoM: {global_com}")

    export_raw_mesh(parts)
    generate_3d_torque_map(parts, total_mass, global_com)
    generate_2d_areal_mass_heatmap(parts)
else:
    print(f"Failed to load any parts for object {OBJECT_ID}.")