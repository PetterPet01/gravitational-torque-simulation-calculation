import open3d as o3d
import numpy as np
import copy

mesh = o3d.io.read_triangle_mesh("4500/raw_textured/4500_raw.obj", True)
print("Before: textures =", len(mesh.textures), "uvs =", len(mesh.triangle_uvs))

mesh_back = copy.deepcopy(mesh)
tri_back = np.asarray(mesh_back.triangles)
mesh_back.triangles = o3d.utility.Vector3iVector(tri_back[:, ::-1])
if mesh_back.has_triangle_uvs():
    uvs = np.asarray(mesh_back.triangle_uvs).reshape(-1, 3, 2)
    mesh_back.triangle_uvs = o3d.utility.Vector2dVector(uvs[:, ::-1, :].reshape(-1, 2))
if mesh_back.has_vertex_normals():
    mesh_back.vertex_normals = o3d.utility.Vector3dVector(-np.asarray(mesh_back.vertex_normals))

mesh_combined = mesh + mesh_back
print("After +: textures =", len(mesh_combined.textures), "uvs =", len(mesh_combined.triangle_uvs))
