"""
3D Interactive Viewer for PhysX Mobility Objects
=================================================
Visualizes the raw 3D object and its torque sensitivity heatmap
side-by-side using Open3D.

Usage:
    python viewer3d.py                          # defaults to generated PLY files
    python viewer3d.py --object my_obj.ply --torque my_torque.ply

Controls:
    Left Mouse   - Rotate
    Middle Mouse  - Pan
    Scroll        - Zoom
    R             - Reset view
    Q / Esc       - Quit
"""

import open3d as o3d
import numpy as np
import argparse
import os


# def load_mesh(filepath):
#     """Load a PLY or OBJ mesh and return an Open3D TriangleMesh."""
#     if not os.path.exists(filepath):
#         print(f"Error: {filepath} not found. Run main.py first to generate it.")
#         return None

#     # Open3D natively handles OBJ textures if enable_post_processing=True
#     mesh = o3d.io.read_triangle_mesh(filepath, True)
#     mesh.compute_vertex_normals()

#     # Make mesh double-sided to fix Open3D's unlit white backfaces
#     import copy
#     mesh_back = copy.deepcopy(mesh)
#     tri_back = np.asarray(mesh_back.triangles)
#     if len(tri_back) > 0:
#         mesh_back.triangles = o3d.utility.Vector3iVector(tri_back[:, ::-1])
#         if mesh_back.has_triangle_uvs():
#             uvs = np.asarray(mesh_back.triangle_uvs).reshape(-1, 3, 2)
#             mesh_back.triangle_uvs = o3d.utility.Vector2dVector(uvs[:, ::-1, :].reshape(-1, 2))
#         if mesh_back.has_vertex_normals():
#             mesh_back.vertex_normals = o3d.utility.Vector3dVector(-np.asarray(mesh_back.vertex_normals))
#         mesh = mesh + mesh_back

#     return mesh

def load_mesh(filepath):
    """Load a PLY or OBJ mesh and return an Open3D TriangleMesh."""
    if not os.path.exists(filepath):
        print(f"Error: {filepath} not found. Run main.py first to generate it.")
        return None

    # Open3D natively handles OBJ textures if enable_post_processing=True
    mesh = o3d.io.read_triangle_mesh(filepath, True)

    # Make mesh double-sided IN-PLACE
    if len(mesh.triangles) > 0:
        # =========================================================
        # 1. EXTRACT ALL DATA FIRST (before Open3D auto-clears anything)
        # =========================================================
        verts = np.asarray(mesh.vertices)
        tris = np.asarray(mesh.triangles)
        num_verts = len(verts)

        has_vc = mesh.has_vertex_colors()
        if has_vc:
            cols = np.asarray(mesh.vertex_colors)

        has_uvs = mesh.has_triangle_uvs()
        if has_uvs:
            uvs = np.asarray(mesh.triangle_uvs).reshape(-1, 3, 2)

        has_mat_ids = mesh.has_triangle_material_ids()
        if has_mat_ids:
            mat_ids = np.asarray(mesh.triangle_material_ids)

        # =========================================================
        # 2. REASSIGN AND DUPLICATE
        # =========================================================
        
        # Duplicate vertices
        mesh.vertices = o3d.utility.Vector3dVector(np.vstack([verts, verts]))
        
        # Duplicate and flip triangles
        mesh.triangles = o3d.utility.Vector3iVector(np.vstack([tris, tris[:, ::-1] + num_verts]))

        # Restore and duplicate vertex colors (Torque Map)
        if has_vc:
            mesh.vertex_colors = o3d.utility.Vector3dVector(np.vstack([cols, cols]))

        # Restore and duplicate UVs (Raw Object Textures)
        if has_uvs:
            uvs_back = uvs[:, ::-1, :]
            mesh.triangle_uvs = o3d.utility.Vector2dVector(np.vstack([uvs, uvs_back]).reshape(-1, 2))
            
        # Restore and duplicate Material IDs
        if has_mat_ids:
            mesh.triangle_material_ids = o3d.utility.IntVector(np.concatenate([mat_ids, mat_ids]))

        # Recompute normals so the shading works!
        mesh.compute_triangle_normals()
        mesh.compute_vertex_normals()

    return mesh
    
def create_com_marker(com, radius=0.003):
    """Create a small sphere at the Center of Mass location."""
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    sphere.translate(com)
    sphere.paint_uniform_color([1.0, 0.2, 0.2])  # Red marker
    sphere.compute_vertex_normals()
    return sphere


def create_axes(origin=None, size=0.05):
    """Create a coordinate frame axes indicator."""
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)
    if origin is not None:
        axes.translate(origin)
    return axes


def view_single(mesh, title="3D Viewer", com=None):
    """Show a single mesh in an Open3D window with vertex colors enabled."""
    geometries = [mesh]

    if com is not None:
        geometries.append(create_com_marker(com))
        # geometries.append(create_axes(com))

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=1280, height=720)

    for geom in geometries:
        vis.add_geometry(geom)

    # Enable backface rendering
    opt = vis.get_render_option()
    opt.mesh_show_back_face = True
    opt.light_on = True

    vis.run()
    vis.destroy_window()


def view_side_by_side(mesh_raw, mesh_torque, com=None):
    """Show raw object and torque map side-by-side in one Open3D window."""

    # Compute bounding box width for offset
    bbox = mesh_raw.get_axis_aligned_bounding_box()
    offset = (bbox.max_bound[0] - bbox.min_bound[0]) * 1.5

    # Shift torque mesh to the right
    mesh_torque_shifted = o3d.geometry.TriangleMesh(mesh_torque)
    mesh_torque_shifted.translate([offset, 0, 0])

    # Paint raw mesh a neutral light gray (only if no vertex colors AND no textures)
    has_textures = hasattr(mesh_raw, "textures") and len(mesh_raw.textures) > 0
    if not mesh_raw.has_vertex_colors() and not has_textures:
        mesh_raw.paint_uniform_color([0.7, 0.75, 0.8])
        
    geometries = [mesh_raw, mesh_torque_shifted]

    # Add CoM markers for both
    if com is not None:
        geometries.append(create_com_marker(com, radius=0.003))
        # geometries.append(create_axes(com, size=0.03))

        com_shifted = com.copy()
        com_shifted[0] += offset
        geometries.append(create_com_marker(com_shifted, radius=0.003))

    # Add a separator line between the two
    mid_x = offset / 2
    line_pts = np.array([
        [mid_x, bbox.min_bound[1], bbox.min_bound[2]],
        [mid_x, bbox.max_bound[1], bbox.max_bound[2]],
    ])
    line = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(line_pts),
        lines=o3d.utility.Vector2iVector([[0, 1]]),
    )
    line.colors = o3d.utility.Vector3dVector([[0.4, 0.4, 0.4]])
    geometries.append(line)

    vis = o3d.visualization.Visualizer()
    vis.create_window(
        window_name="Left: Raw Object  |  Right: Torque Sensitivity Map",
        width=1600, height=800
    )
    for geom in geometries:
        vis.add_geometry(geom)

    opt = vis.get_render_option()
    opt.mesh_show_back_face = True

    vis.run()
    vis.destroy_window()


def main():
    parser = argparse.ArgumentParser(description="3D Viewer for PhysX Mobility Objects")
    parser.add_argument("--object", default="3D_Object.ply",
                        help="Path to the raw object PLY file")
    parser.add_argument("--torque", default="3D_Torque_Sensitivity_Map.ply",
                        help="Path to the torque-colored PLY file")
    parser.add_argument("--mode", choices=["both", "object", "torque"], default="both",
                        help="What to display: 'both' (side-by-side), 'object', or 'torque'")
    args = parser.parse_args()

    # Load meshes — transparently upgrade a _raw.ply path to the OBJ if available
    obj_path = args.object
    if obj_path.endswith(".ply"):
        obj_dir = os.path.join(os.path.dirname(obj_path), "raw_textured")
        obj_id  = os.path.basename(obj_path).replace("_raw.ply", "")
        alt     = os.path.join(obj_dir, f"{obj_id}_raw.obj")
        if os.path.exists(alt):
            print(f"Found OBJ → using {alt}")
            obj_path = alt

    mesh_raw = load_mesh(obj_path)
    mesh_torque = load_mesh(args.torque)

    # Estimate CoM from the raw mesh centroid
    com = None
    if mesh_raw is not None:
        com = np.asarray(mesh_raw.get_center())
        print(f"Mesh center (approx CoM): {com}")

    if args.mode == "object":
        if mesh_raw is None:
            return
            
        # Update this check here too!
        has_textures = hasattr(mesh_raw, "textures") and len(mesh_raw.textures) > 0
        if not mesh_raw.has_vertex_colors() and not has_textures:
            mesh_raw.paint_uniform_color([0.7, 0.75, 0.8])
            
        view_single(mesh_raw, title="Raw 3D Object", com=com)

    elif args.mode == "torque":
        if mesh_torque is None:
            return
        view_single(mesh_torque, title="3D Torque Sensitivity Map", com=com)

    else:  # both
        if mesh_raw is None or mesh_torque is None:
            # Fallback: show whichever is available
            available = mesh_raw or mesh_torque
            if available is None:
                print("No PLY files found. Run main.py first.")
                return
            view_single(available, com=com)
        else:
            view_side_by_side(mesh_raw, mesh_torque, com=com)


if __name__ == "__main__":
    main()
