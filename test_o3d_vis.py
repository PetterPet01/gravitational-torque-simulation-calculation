import open3d as o3d

mesh = o3d.io.read_triangle_mesh("4500/raw_textured/4500_raw.obj", True)

vis = o3d.visualization.Visualizer()
vis.create_window()
vis.add_geometry(mesh)

opt = vis.get_render_option()
opt.mesh_show_back_face = True
# Try not setting mesh_color_option to Color
vis.poll_events()
vis.update_renderer()
vis.capture_screen_image("test_vis.png")
vis.destroy_window()
