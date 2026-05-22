import open3d as o3d
import os
import numpy as np

def fast_density_filter(pcd, k=20, density_threshold=0.3):
    """
    Approximate density-based filter (faster replacement for remove_radius_outlier).
    Keeps points that have sufficiently high neighbor density.
    """
    import numpy as np
    from scipy.spatial import cKDTree

    points = np.asarray(pcd.points)
    tree = cKDTree(points)
    dists, _ = tree.query(points, k=k)
    mean_dists = np.mean(dists[:, 1:], axis=1)
    density = 1.0 / (mean_dists + 1e-8)
    threshold = np.mean(density) * density_threshold

    mask = density > threshold
    print(f"⚡ Fast density filter kept {np.sum(mask):,}/{len(points):,} points")
    filtered = pcd.select_by_index(np.where(mask)[0])
    return filtered


def visualize_ply_room(ply_file_path):
    """
    Cleans and visualizes a .ply file representing a closed 3D room using Open3D,
    with adaptive outlier removal, lighting, and improved camera settings.

    Args:
        ply_file_path (str): Path to the .ply file.
    """

    if not os.path.exists(ply_file_path):
        print(f"❌ Error: File not found at '{ply_file_path}'")
        return

    try:
        # --- Load the point cloud ---
        pcd = o3d.io.read_point_cloud(ply_file_path)
        # pcd = pcd.voxel_down_sample(voxel_size=0.01)
        # print(f"🔹 Downsampled to {len(pcd.points):,} points")

        if not pcd.has_points():
            print(f"❌ Error: No valid points found in '{ply_file_path}'")
            return

        points = np.asarray(pcd.points)
        n_points = len(points)
        print(f"✅ Loaded {n_points:,} points from '{ply_file_path}'")

        # --- Automatically adapt filtering parameters ---
        bounds = pcd.get_axis_aligned_bounding_box()
        size = bounds.get_max_bound() - bounds.get_min_bound()
        diag_len = np.linalg.norm(size)

        # Typical adaptive rules:
        nb_neighbors = int(np.clip(n_points * 0.001, 20, 60))
        std_ratio = np.clip(diag_len / 5, 1.0, 3.0)
        radius = diag_len * 0.02
        min_points = max(5, int(n_points * 0.0002))

        print(f"⚙️ Adaptive parameters:")
        print(f"   • nb_neighbors = {nb_neighbors}")
        print(f"   • std_ratio    = {std_ratio:.2f}")
        print(f"   • radius       = {radius:.3f}")
        print(f"   • min_points   = {min_points}")

        # --- Step 1: Statistical outlier removal ---
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
        print(f"🧹 After statistical filtering: {len(ind):,} points")

        # --- Step 2: Radius-based outlier removal ---
        # pcd, ind = pcd.remove_radius_outlier(nb_points=min_points, radius=radius)
        # print(f"🧹 After radius filtering: {len(ind):,} points")
        pcd = fast_density_filter(pcd, k=20, density_threshold=0.4)

        # --- Step 3: Estimate and orient normals ---
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=diag_len * 0.03, max_nn=50))
        if pcd.has_normals():
            points = np.asarray(pcd.points)
            normals = np.asarray(pcd.normals)
            centroid = np.mean(points, axis=0)
            for i in range(len(normals)):
                if np.dot(normals[i], centroid - points[i]) < 0:
                    normals[i] = -normals[i]
            pcd.normals = o3d.utility.Vector3dVector(normals)

        # --- Step 4: Export cleaned file ---
        out_path = os.path.splitext(ply_file_path)[0] + "_cleaned.ply"
        o3d.io.write_point_cloud(out_path, pcd)
        print(f"💾 Cleaned point cloud saved to '{out_path}'")

        # --- Step 5: Visualize cleaned result ---
        bounds = pcd.get_axis_aligned_bounding_box()
        center = bounds.get_center()
        size = bounds.get_max_bound() - bounds.get_min_bound()
        zoom = 1.0 / np.max(size)
        front = [0.5, -0.5, -0.5]
        lookat = center
        up = [0, 1, 0]

        print("👀 Opening visualization window...")
        o3d.visualization.draw_geometries([pcd],
                                          zoom=zoom,
                                          front=front,
                                          lookat=lookat,
                                          up=up,
                                          point_show_normal=False)

    except Exception as e:
        print(f"❗ An error occurred: {e}")


if __name__ == "__main__":
    file_path = '/home/pet/Projects/VisualAidProduct/images_examples/wowie/two_dogs_scene_Raw.ply'
    visualize_ply_room(file_path)
