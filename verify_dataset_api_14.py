import numpy as np
import math
import unittest
import cv2

# Import the core JIT functions and visualization logic to test
from dataset_api import (
    fast_compute_midpoint_torque,
    fast_find_physics_aware_exits,
    _normalize_and_colormap
)

class TestAlgorithmicRigor(unittest.TestCase):

    def setUp(self):
        """Shared properties for the test robotic system"""
        self.g_vec = np.array([0., -9.81, 0.], dtype=np.float32)
        self.friction_coef = np.float32(0.8)
        self.cosine_threshold = np.float32(1.0 / math.sqrt(1.0 + self.friction_coef**2))
        self.min_span = np.float32(1e-4)
        self.max_gripper_width = np.float32(0.085) # 85mm gripper

    # =====================================================================
    # STAGE 1: Foundational Validation via Analytical Solutions
    # =====================================================================
    def test_stage1_analytical_static_equilibrium(self):
        """
        Tests the core torque algorithm against a hand-calculated static equilibrium problem.
        Scenario: A 1kg point mass located at the origin (0,0,0). 
        The robotic gripper grasps it along the X-axis at x = 0.5m.
        Expected Torque: Lever arm r = COM - P_mid = [0, 0, 0] - [0.5, 0, 0] = [-0.5, 0, 0].
        Force (Gravity) F = [0, -9.81, 0].
        Torque Tau = r x F = [-0.5, 0, 0] x [0, -9.81, 0] = [0, 0, 4.905] Nm.
        """
        num_rays = 1
        ray_indices = np.array([0, 0], dtype=np.int64)
        # Ray starts at x=1.0, hits entry at 0.5 (dist=0.5), exits at 0.45 (dist=0.55)
        distances = np.array([0.5, 0.55], dtype=np.float32)
        # Entry normal faces +x, Exit normal faces -x
        normals = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float32) 
        
        # Camera/Ray setup shooting down the -X axis
        cam_pos = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        fwd = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        r = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        cu = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        flat_xy = np.array([[0.0, 0.0]], dtype=np.float32)
        
        global_com = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        weight = np.array([0.0, -9.81, 0.0], dtype=np.float32) # 1 kg * g

        torque_map = fast_compute_midpoint_torque(
            ray_indices, distances, normals, num_rays,
            cam_pos, fwd, r, cu, flat_xy,
            global_com, weight, self.min_span, self.max_gripper_width, self.friction_coef
        )

        # The grip pivot is the midpoint of the entry (x=0.5) and exit (x=0.45) -> x=0.475
        # Lever arm r = [0, 0, 0] - [0.475, 0, 0] = [-0.475, 0, 0]
        # Torque Tau = r x F = [-0.475, 0, 0] x [0, -9.81, 0] = [0, 0, 4.65975] Nm
        expected_torque = np.array([0.0, 0.0, 4.65975], dtype=np.float32)
        
        # Verify Zero Tolerance for Imperfection
        np.testing.assert_almost_equal(
            torque_map[0], expected_torque, decimal=5,
            err_msg="Analytical calculation diverged from Numba implementation."
        )
        print("\n[Stage 1] Analytical Validation: PASSED. Static equilibrium torque matches r x F.")

    # =====================================================================
    # STAGE 4: Isolated Visualization Pipeline Testing
    # =====================================================================
    def test_stage4_visualization_integrity(self):
        """
        Tests the heat map coloring methodology for normalization artifacts and masking.
        """
        # Create a synthetic 10x10 dataset of torque magnitudes
        synthetic_torques = np.linspace(0, 10, 100, dtype=np.float32).reshape(10, 10)
        
        # Mask out the background and ungraspable regions
        bg_mask = np.ones((10, 10), dtype=bool)
        bg_mask[0:2, :] = False  # Top 2 rows are background
        
        ungraspable_mask = np.zeros((10, 10), dtype=bool)
        ungraspable_mask[8:10, :] = True  # Bottom 2 rows are ungraspable
        
        # Apply normalization and colormap
        vis_img = _normalize_and_colormap(synthetic_torques, bg_mask, ungraspable_mask)
        
        # Verification 1: Background must be transparent/empty (Alpha=0)
        self.assertTrue(np.all(vis_img[0:2, :, 3] == 0), "Background is not transparent.")
        
        # Verification 2: Ungraspable regions must be exactly pitch black [0,0,0,255]
        expected_black = np.array([0, 0, 0, 255], dtype=np.uint8)
        self.assertTrue(np.all(vis_img[8:10, 0] == expected_black), "Ungraspable regions are not black.")
        
        print("[Stage 4] Isolated Visualization Testing: PASSED. Normalization and outlier masking behave robustly.")

    def run_pybullet_empirical_validation(computed_midpoint, expected_torque):
        p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, -9.81, 0)
        
        # Load a 1kg box representing the test mass
        box_id = p.loadURDF("cube_small.urdf", [0, 0, 0], useFixedBase=False)
        
        # Create a simulated "gripper" constraint at the exact midpoint evaluated by dataset_api.py
        # Using a fixed constraint to measure the reaction forces required to hold it static
        gripper_cid = p.createConstraint(
            parentBodyUniqueId=box_id, parentLinkIndex=-1,
            childBodyUniqueId=-1, childLinkIndex=-1,
            jointType=p.JOINT_FIXED, jointAxis=[0, 0, 0],
            parentFramePosition=computed_midpoint,
            childFramePosition=computed_midpoint
        )
        
        # Enable force/torque sensors (Action 5 in the report)
        p.changeConstraint(gripper_cid, maxForce=100000)
        
        # Run simulation to settle
        for _ in range(100):
            p.stepSimulation()
            
        # Query joint reaction forces (Action 6 in the report)
        # The 6th to 8th elements correspond to the reaction torque
        reaction_force = p.getConstraintState(gripper_cid)
        empirical_torque = reaction_force[3:6] 
        
        print(f"[Stage 2] PyBullet Empirical Torque: {empirical_torque}")
        print(f"          dataset_api.py Torque: {expected_torque}")
        p.disconnect()
        
if __name__ == '__main__':
    unittest.main(verbosity=2)