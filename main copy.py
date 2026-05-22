import open3d as o3d
import os
import numpy as np

def visualize_ply_room(ply_file_path):
    """
    Visualizes a .ply file representing a closed 3D room using Open3D,
    with improved lighting and camera settings.

    Args:
        ply_file_path (str): The path to the .ply file.
    """

    if not os.path.exists(ply_file_path):
        print(f"Error: File not found at '{ply_file_path}'")
        return

    try:
        # Read the point cloud from the .ply file
        point_cloud = o3d.io.read_point_cloud(ply_file_path)

        # Check if the point cloud is valid
        if not point_cloud.has_points():
            print(f"Error: Could not read valid point cloud data from '{ply_file_path}'")
            return

        # Estimate normals for better shading (important for room-like structures)
        point_cloud.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))

        # Orient normals consistently (outward facing) - ALTERNATIVE METHOD
        # This method manually orients the normals using a simple heuristic
        # (useful if `orient_normals_towards_camera` is not available).
        if point_cloud.has_normals():
            points = np.asarray(point_cloud.points)
            normals = np.asarray(point_cloud.normals)
            centroid = np.mean(points, axis=0)
            for i in range(len(normals)):
                vector_to_centroid = centroid - points[i]
                if np.dot(normals[i], vector_to_centroid) < 0:
                    normals[i] = -normals[i]
            point_cloud.normals = o3d.utility.Vector3dVector(normals)

        # Compute convex hull (optional, but can help visualize the overall shape)
        #hull, _ = point_cloud.compute_convex_hull()
        #hull_ls = o3d.geometry.LineSet.create_from_triangle_mesh(hull)
        #hull_ls.paint_uniform_color((1, 0, 0)) #Optional to show the convex hull

        # Define a better viewpoint for a room (adjust as needed)
        #  Experiment with different viewpoints to best showcase your room's structure
        #  These are just starting points; tweak them to your specific room model.
        bounds = point_cloud.get_axis_aligned_bounding_box()
        center = bounds.get_center()
        size = bounds.get_max_bound() - bounds.get_min_bound()
        max_size = np.max(size) #To properly zoom, we need the max bound

        zoom = 1.0 / max_size  # Adjust zoom based on room size.
        front = [0.5, -0.5, -0.5]  #Look direction. Experiment with -/+ values for different perspectives
        lookat = center #Target location for the camera.
        up = [0, 1, 0] # Up direction.  This typically is fine as is.

        # Visualize the point cloud
        o3d.visualization.draw_geometries([point_cloud], #Add hull_ls to visualize convex hull also
                                           zoom=zoom,
                                           front=front,
                                           lookat=lookat,
                                           up=up,
                                           point_show_normal=False) #Change to True if you want to see normals

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    # Replace 'your_ply_file.ply' with the actual path to your .ply file
    # file_path = '/home/pet/Projects/VADAR/02_pallet_reg_<region2>_3Dpts_2.ply' #Example File
    file_path = '/home/pet/Projects/VisualAidProduct/images_examples/wowie/two_dogs_scene_Raw.ply' #Example File
    visualize_ply_room(file_path)