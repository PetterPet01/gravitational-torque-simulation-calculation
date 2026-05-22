import open3d as o3d
import numpy as np

mesh = o3d.io.read_triangle_mesh("4500/raw_textured/4500_raw.obj", True)
print("Has vertices:", len(mesh.vertices) > 0)
print("Has vertex colors:", mesh.has_vertex_colors())
print("Has textures:", mesh.has_textures())
print("Has triangle uvs:", mesh.has_triangle_uvs())

if mesh.has_textures():
    print("Texture shape:", np.asarray(mesh.textures[0]).shape)
