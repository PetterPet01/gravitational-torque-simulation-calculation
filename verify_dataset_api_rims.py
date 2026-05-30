import math
import numpy as np
import trimesh
import unittest

# Assuming the updated dataset_api is in the same directory
from dataset_api import fast_find_physics_aware_exits

class TestHeatmapArtifacts(unittest.TestCase):
    """
    Evaluates the causes of black striation artifacts on object extremities
    (bottom rims, chamfers, and thin caps) in the 3D torque heatmap.
    """

    def setUp(self):
        self.friction_coef = np.float32(0.8)
        self.cosine_threshold = np.float32(1.0 / math.sqrt(1.0 + self.friction_coef ** 2))
        self.min_span = np.float32(1e-4)
        self.max_gripper_width = np.float32(0.085) # 8.5 cm gripper

    def test_hypothesis_1_diagonal_ray_friction_slip(self):
        """
        PROVES HYPOTHESIS 1: Rays originating from rounded edges (fillets) 
        shoot diagonally and fail the friction cone check on the opposite wall.
        """
        # Imagine a cup with diameter 7cm.
        # Ray starts at the bottom chamfer. The normal points 45-deg down/out.
        n_entry = np.array([0.707, -0.707, 0.0], dtype=np.float32)
        
        # Ray direction is strictly opposite to entry normal
        ray_dir = -n_entry # [-0.707, 0.707, 0.0] (Shooting diagonally UP into the cup)
        
        # It hits the opposite wall. The opposite wall is purely vertical.
        n_exit = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        
        distances = np.array([0.0, 0.07], dtype=np.float32) # Hits at 7cm
        normals = np.array([n_entry, n_exit], dtype=np.float32)
        first_indices = np.array([0], dtype=np.int64)

        # Let's temporarily allow infinite gripper width to isolate the friction test
        valid_mask, exit_indices = fast_find_physics_aware_exits(
            distances, normals, first_indices, np.array([ray_dir]),
            self.cosine_threshold, self.min_span, np.float32(999.0)
        )
        
        # Calculate what the exit alignment actually is
        align_exit = abs(np.dot(ray_dir, n_exit))
        
        self.assertFalse(
            valid_mask[0],
            f"\n\n[HYPOTHESIS 1 PROVEN: CHAMFER FRICTION SLIP]\n"
            f"The diagonal ray hit the flat opposite wall.\n"
            f"Exit alignment (cosine) was {align_exit:.3f}.\n"
            f"Friction threshold requires > {self.cosine_threshold:.3f}.\n"
            f"The pipeline rejected the bottom rim because it thinks the EXIT finger will slip."
        )

    def test_hypothesis_2_diagonal_ray_width_exceedance(self):
        """
        PROVES HYPOTHESIS 2: Diagonal rays travel further than the true horizontal 
        thickness of the object, falsely triggering the max_gripper_width limit.
        """
        # True diameter of the cup is 7cm (fits in 8.5cm gripper).
        true_diameter = 0.07
        
        # Ray from a 45-degree bottom chamfer travels diagonally to the opposite top edge.
        # Distance = diameter / cos(45) = 7cm / 0.707 = 9.89cm.
        diagonal_distance = true_diameter / 0.707 
        
        # Assume friction is perfect to isolate the width test
        n_entry = np.array([0.707, -0.707, 0.0], dtype=np.float32)
        n_exit = np.array([0.707, -0.707, 0.0], dtype=np.float32) 
        ray_dir = -n_entry
        
        distances = np.array([0.0, diagonal_distance], dtype=np.float32)
        normals = np.array([n_entry, n_exit], dtype=np.float32)
        first_indices = np.array([0], dtype=np.int64)

        valid_mask, exit_indices = fast_find_physics_aware_exits(
            distances, normals, first_indices, np.array([ray_dir]),
            self.cosine_threshold, self.min_span, self.max_gripper_width
        )
        
        self.assertFalse(
            valid_mask[0],
            f"\n\n[HYPOTHESIS 2 PROVEN: WIDTH EXCEEDANCE]\n"
            f"The cup is {true_diameter*100}cm wide and SHOULD fit in the {self.max_gripper_width*100}cm gripper.\n"
            f"However, the diagonal ray traveled {diagonal_distance*100:.1f}cm.\n"
            f"The pipeline rejected the rim because it thinks the object is too thick at this angle."
        )

    def test_hypothesis_3_area_filter_starvation(self):
        """
        PROVES HYPOTHESIS 3: The [FIX-4] Area Ratio filter aggressively deletes 
        tiny geometric details like caps, threads, and rims.
        """
        # Emulate a mesh with 2 massive cylinder walls, and 100 tiny lid-rim triangles
        wall_areas = np.array([50.0, 50.0]) # Massive triangles
        lid_areas = np.full(100, 0.1)       # Tiny triangles
        
        all_areas = np.concatenate([wall_areas, lid_areas])
        
        # Emulate dataset_api.py logic
        median_area = np.median(all_areas)
        area_ratio = lid_areas / median_area
        
        # Condition from [FIX-4]
        is_graspable = area_ratio > 0.05
        
        # Check if the lid triangles survived
        surviving_lid_triangles = np.sum(is_graspable)
        
        self.assertEqual(
            surviving_lid_triangles, 0,
            f"\n\n[HYPOTHESIS 3 PROVEN: AREA FILTER STARVATION]\n"
            f"Median face area is heavily skewed by the big faces ({median_area:.2f}).\n"
            f"Lid face area is {lid_areas[0]:.2f}. Ratio is {(lid_areas[0]/median_area):.3f}.\n"
            f"Because ratio < 0.05, ALL 100 lid triangles were painted black and rejected, "
            f"ignoring their actual graspability."
        )

if __name__ == "__main__":
    unittest.main(verbosity=2)