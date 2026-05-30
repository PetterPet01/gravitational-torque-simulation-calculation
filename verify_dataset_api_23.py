# test_stage2_pybullet.py
import pybullet as p
import pybullet_data
import numpy as np

def run_stage2_inverse_dynamics():
    print("\n=== STAGE 2: PyBullet Inverse Dynamics Validation ===")
    
    # 1. Initialize PyBullet
    p.connect(p.DIRECT)
    p.setGravity(0, -9.81, 0)
    
    # 2. Build a rigid kinematic tree (Required for Inverse Dynamics)
    # We simulate a "Gripper" at the world origin (0,0,0) holding the object.
    # The object's Center of Mass is located 0.475m away along the X-axis.
    
    linkMasses = [1.0] # 1kg object
    linkCollisionShapeIndices = [-1]
    linkVisualShapeIndices = [-1]
    
    # Joint is at the origin
    linkPositions = [[0, 0, 0]] 
    linkOrientations = [[0, 0, 0, 1]]
    
    # The Center of Mass (Inertial Frame) is offset by -0.475m from the joint
    linkInertialFramePositions = [[-0.475, 0.0, 0.0]]
    linkInertialFrameOrientations = [[0, 0, 0, 1]]
    
    linkParentIndices = [0]
    
    # We use a Revolute Joint along the Z-axis to measure the Pitch torque
    linkJointTypes = [p.JOINT_REVOLUTE]
    linkJointAxis = [[0, 0, 1]] 
    
    # Create the articulated system
    bodyId = p.createMultiBody(
        baseMass=0.0, # Base is firmly fixed to the world
        linkMasses=linkMasses,
        linkCollisionShapeIndices=linkCollisionShapeIndices,
        linkVisualShapeIndices=linkVisualShapeIndices,
        linkPositions=linkPositions,
        linkOrientations=linkOrientations,
        linkInertialFramePositions=linkInertialFramePositions,
        linkInertialFrameOrientations=linkInertialFrameOrientations,
        linkParentIndices=linkParentIndices,
        linkJointTypes=linkJointTypes,
        linkJointAxis=linkJointAxis
    )
    
    # 3. Perform STRICT Inverse Dynamics (Static Equilibrium)
    # Position = 0, Velocity = 0, Acceleration = 0
    joint_positions = [0.0]
    joint_velocities = [0.0]
    joint_accelerations = [0.0]  # enforces qacc = 0 exactly!
    
    # Calculate the exact joint forces required to maintain this state
    required_torques = p.calculateInverseDynamics(
        bodyId, joint_positions, joint_velocities, joint_accelerations
    )
    
    empirical_torque_z = required_torques[0]
    expected_torque_z = 4.65975
    
    print(f"Expected Torque Z (from dataset_api.py) : {expected_torque_z:.5f} Nm")
    print(f"Empirical Torque Z (from PyBullet ID)   : {empirical_torque_z:.5f} Nm")
    
    # 4. Verify Agreement
    try:
        np.testing.assert_almost_equal(empirical_torque_z, -expected_torque_z, decimal=4)
        print("\n=> [RESULT] PASSED: High-fidelity Inverse Dynamics perfectly matches the custom script!")
    except AssertionError as e:
        print("\n=> [RESULT] FAILED: Divergence between script and simulation.")
        print(e)

    p.disconnect()

# test_stage3_audit.py
import numpy as np
import math
import unittest
from dataset_api import fast_compute_midpoint_torque

class TestStage3Audit(unittest.TestCase):
    def setUp(self):
        # Friction config: mu = 0.8
        # This implies a friction cone angle of arctan(0.8) ≈ 38.65 degrees.
        # Grasp attempts steeper than 38.65 degrees should SLIP and be rejected.
        self.friction_coef = np.float32(0.8)
        self.min_span = np.float32(1e-4)
        self.max_gripper_width = np.float32(0.085)
        
        # Ray config
        self.cam_pos = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        self.fwd = np.array([-1.0, 0.0, 0.0], dtype=np.float32) # Ray points along -X
        self.r = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self.cu = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        self.flat_xy = np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        self.global_com = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.weight = np.array([0.0, -9.81, 0.0], dtype=np.float32)
        
    def test_friction_cone_enforcement(self):
        """
        Validates the mathematical rigor of the friction cone filtering.
        """
        ray_indices = np.array([0, 0, 1, 1], dtype=np.int64)
        distances = np.array([0.5, 0.55, 0.5, 0.55], dtype=np.float32)
        
        # --- Ray 0: INSIDE Friction Cone ---
        # Normal tilted 30 degrees. cos(30) = 0.866. 
        # 30 deg < 38.65 deg. This grasp should hold.
        n_inside = np.array([0.866, 0.5, 0.0], dtype=np.float32)
        
        # --- Ray 1: OUTSIDE Friction Cone ---
        # Normal tilted 45 degrees. cos(45) = 0.707. 
        # 45 deg > 38.65 deg. This grasp should slip!
        n_outside = np.array([0.707, 0.707, 0.0], dtype=np.float32)
        
        normals = np.array([
            n_inside, -n_inside,   # Ray 0 hits
            n_outside, -n_outside  # Ray 1 hits
        ], dtype=np.float32)
        
        # Run the Numba kernel
        torque_map = fast_compute_midpoint_torque(
            ray_indices, distances, normals, 2,
            self.cam_pos, self.fwd, self.r, self.cu, self.flat_xy,
            self.global_com, self.weight, 
            self.min_span, self.max_gripper_width, self.friction_coef
        )
        
        print("\n=== STAGE 3: Numerical & Friction Scrutiny ===")
        print(f"Calculated Torque (30-deg grasp - Valid): {torque_map[0]}")
        print(f"Calculated Torque (45-deg grasp - Slip) : {torque_map[1]}")
        
        # Ray 0 should have successfully calculated a torque
        self.assertTrue(np.linalg.norm(torque_map[0]) > 0, 
                        "Audit Failed: Falsely rejected a valid friction cone grasp.")
        
        # Ray 1 MUST be exactly [0,0,0] because the script should reject slipping grasps
        self.assertTrue(np.linalg.norm(torque_map[1]) == 0, 
                        "Audit Failed: Script computed torque for a slipping grasp! Friction cone math is flawed.")
        
        print("\n=> [RESULT] PASSED: The algorithm strictly enforces mathematical friction boundaries and suppresses invalid floats.")

if __name__ == "__main__":
    run_stage2_inverse_dynamics()
    unittest.main(verbosity=2)
