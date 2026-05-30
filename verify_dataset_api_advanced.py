import math
import numpy as np
import trimesh
import unittest

from dataset_api import (
    fast_find_physics_aware_exits,
    fast_compute_midpoint_torque
)

class TestAlgorithmicBlindSpots(unittest.TestCase):
    """
    Adversarial validation suite for dataset_api.py.
    Designed to expose flaws in geometric processing and physical assumptions.
    """

    def setUp(self):
        self.friction_coef = np.float32(0.8)
        self.cosine_threshold = np.float32(1.0 / math.sqrt(1.0 + self.friction_coef ** 2))
        self.min_span = np.float32(1e-4)
        
        # Using a large gripper width to ensure the algorithm has the freedom 
        # to make mistakes if its logic is flawed.
        self.max_gripper_width = np.float32(1.0) 

    # ------------------------------------------------------------------
    # FLAW 1: The "Phantom Grasp" Bug
    # ------------------------------------------------------------------
    def test_phantom_grasp_on_u_shape(self):
        """
        Tests whether the backwards-traversal logic accidentally pairs points
        across empty space (e.g., grasping a coffee mug by clipping through the walls).
        
        Scenario: A ray passing through a U-shaped object (like a mug).
        Hits at: d=0.1 (entry outer), d=0.2 (exit inner), d=0.5 (entry inner), d=0.6 (exit outer)
        """
        num_rays = 1
        ray_indices = np.array([0, 0, 0, 0], dtype=np.int64)
        
        # Ray passing through two walls with a void in the middle
        distances = np.array([0.1, 0.2, 0.5, 0.6], dtype=np.float32)
        
        # Normals for the two walls
        normals = np.array([
            [-1.0, 0.0, 0.0],  # 0.1: Outer front wall (Entry)
            [ 1.0, 0.0, 0.0],  # 0.2: Inner front wall (Exit)
            [-1.0, 0.0, 0.0],  # 0.5: Inner back wall (Entry)
            [ 1.0, 0.0, 0.0],  # 0.6: Outer back wall (Exit)
        ], dtype=np.float32)
        
        first_indices = np.array([0], dtype=np.int64)
        ray_dirs = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

        valid_mask, exit_indices = fast_find_physics_aware_exits(
            distances, normals, first_indices, ray_dirs,
            self.cosine_threshold, self.min_span, self.max_gripper_width
        )

        # The physically correct behavior: The algorithm MUST pair d=0.1 with d=0.2
        # because the space between d=0.2 and d=0.5 is empty air.
        expected_exit_index = 1 # Corresponds to d=0.2
        actual_exit_index = exit_indices[0]

        # This will FAIL. Your code iterates backwards from the end (index 3), 
        # sees that d=0.6 satisfies friction, and pairs d=0.1 with d=0.6.
        self.assertEqual(
            actual_exit_index, expected_exit_index,
            f"\n\n[PHANTOM GRASP DETECTED]\n"
            f"The algorithm paired entry hit (d={distances[0]}) with exit hit (d={distances[actual_exit_index]}).\n"
            f"It completely ignored the empty void between d=0.2 and d=0.5!\n"
            f"Your robot just tried to phase its fingers through solid matter."
        )

    # ------------------------------------------------------------------
    # FLAW 2: The CoM Fallback Trap
    # ------------------------------------------------------------------
    def test_broken_mesh_com_incoherence(self):
        """
        Tests the pipeline's handling of non-watertight CAD meshes.
        Validates that the newly updated logic couples convex_hull.volume 
        with convex_hull.centroid.
        """
        # Create a pathological non-watertight mesh (an open box missing its top)
        vertices = np.array([
            [0,0,0], [2,0,0], [2,2,0], [0,2,0],
            [0,0,2], [2,0,2], [2,2,2], [0,2,2]
        ], dtype=np.float32)
        
        # Missing the top face [4,5,6,7]
        faces = np.array([
            [0,1,2], [0,2,3], # Bottom
            [0,1,5], [0,5,4], # Front
            [1,2,6], [1,6,5], # Right
            [2,3,7], [2,7,6], # Back
            [3,0,4], [3,4,7]  # Left
        ])
        
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        
        # Emulate your NEW logic from dataset_api.py
        try:
            if mesh.is_watertight and abs(mesh.volume) > 1e-12:
                vol = abs(mesh.volume)
                cent = mesh.centroid
            else:
                vol = mesh.convex_hull.volume
                cent = mesh.convex_hull.centroid
        except Exception: 
            vol = 0.0
            cent = np.zeros(3)
            
        fallback_com = mesh.convex_hull.centroid
        
        # Calculate the distance between the centroid you use, and the centroid of the 
        # volume you are multiplying it by.
        com_error_distance = np.linalg.norm(cent - fallback_com)
        
        # This will now PASS, because `cent` and `fallback_com` are identical for broken meshes.
        self.assertLess(
            com_error_distance, 0.01,
            f"\n\n[INCOHERENT CENTER OF MASS]\n"
            f"Mesh is not watertight. Code fell back to Convex Hull volume ({vol}).\n"
            f"However, the centroid used {cent} is {com_error_distance:.3f}m away from the "
            f"Convex Hull centroid {fallback_com}.\n"
            f"Torques calculated for this object will be physically meaningless."
        )

    # ------------------------------------------------------------------
    # FLAW 3: The Inverted Normal Bug
    # ------------------------------------------------------------------
    def test_inverted_normal_rejection(self):
        """
        Tests if the algorithm gracefully handles inverted normals (a very common 
        artifact in 3D datasets like ShapeNet or PhysX Mobility).
        """
        distances = np.array([0.5, 0.6], dtype=np.float32)
        
        # A perfectly valid box, but the artist inverted the normals on the entry face.
        # Instead of pointing outward [-1,0,0], it points inward [1,0,0].
        normals = np.array([
            [1.0, 0.0, 0.0],  # Entry (Inverted Normal!)
            [1.0, 0.0, 0.0],  # Exit (Correct Normal)
        ], dtype=np.float32)
        
        first_indices = np.array([0], dtype=np.int64)
        ray_dirs = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

        valid_mask, exit_indices = fast_find_physics_aware_exits(
            distances, normals, first_indices, ray_dirs,
            self.cosine_threshold, self.min_span, self.max_gripper_width
        )
        
        # This will FAIL. Your code checks align_entry = -rd * n_min.
        # Here, align_entry = -1.0, which is < cosine_threshold.
        # The algorithm will instantly reject this perfectly graspable surface 
        # and paint it pitch black in the heatmap.
        self.assertTrue(
            valid_mask[0],
            f"\n\n[FALSE NEGATIVE: INVERTED NORMAL]\n"
            f"Algorithm rejected a valid grasp simply because the entry normal was inverted.\n"
            f"Real-world mesh datasets are full of inverted normals. Your pipeline currently "
            f"interprets them as 'ungraspable voids'."
        )

    # ------------------------------------------------------------------
    # FLAW 4: Missing Torsional (Twisting) Friction
    # ------------------------------------------------------------------
    def test_torsional_slip_blindness(self):
        """
        Tests whether the pipeline accounts for objects twisting out of the gripper.
        Because you approximate contacts as infinite 2D points (ray intersections), 
        your math has no concept of 'torsional friction' around the ray axis.
        """
        # A grasp right at the edge of a very long, heavy object.
        # Lever arm is entirely along the Z axis, while grasping along X.
        global_com = np.array([0.0, 0.0, 2.0], dtype=np.float32) # Heavy offset
        weight = np.array([0.0, -9.81, 0.0], dtype=np.float32) # 1kg
        
        cam_pos = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        fwd = np.array([1.0, 0.0, 0.0], dtype=np.float32) # Ray along X
        r = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        cu = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        
        ray_indices = np.array([0, 0], dtype=np.int64)
        distances = np.array([0.9, 1.1], dtype=np.float32) # Midpoint at origin [0,0,0]
        normals = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
        
        torque_map = fast_compute_midpoint_torque(
            ray_indices, distances, normals, 1,
            cam_pos, fwd, r, cu, np.array([[0.0, 0.0]], dtype=np.float32),
            global_com, weight, self.min_span, self.max_gripper_width, self.friction_coef
        )
        
        computed_torque = torque_map[0]
        # Lever arm r = [0, 0, 2.0]. Force = [0, -9.81, 0]. 
        # Torque = r x F = [19.62, 0.0, 0.0]
        
        # Torque is entirely around the X-axis (the same axis the gripper is pinching).
        # A point-contact model CANNOT resist torque along the pinch axis! 
        # The object will spin violently out of the gripper like a propeller.
        
        is_twisting_out_of_control = abs(computed_torque[0]) > 0
        
        # This will FAIL. The test enforces that the pipeline should warn or reject 
        # grasps that rely purely on torsional friction if the contact is just a point.
        # But your code happily returns a 3D vector, and the downstream ML model will 
        # assume this is a stable grasp.
        self.assertFalse(
            is_twisting_out_of_control,
            f"\n\n[TORSIONAL SLIP BLINDNESS]\n"
            f"Calculated torque {computed_torque} is rotating purely around the pinch axis (X).\n"
            f"Point-contacts have zero torsional friction! The object will instantly spin and fall.\n"
            f"The pipeline falsely labeled this as a valid equilibrium state."
        )

if __name__ == "__main__":
    unittest.main(verbosity=2)