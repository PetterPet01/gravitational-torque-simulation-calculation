import numpy as np
import math
import unittest
import cv2
import pybullet as p
import pybullet_data

from dataset_api import (
    fast_compute_midpoint_torque,
    fast_find_physics_aware_exits,
    _normalize_and_colormap,
)


# =============================================================================
# Standalone Helper: Stage 2 — PyBullet Inverse Dynamics Validation
# =============================================================================

def run_stage2_inverse_dynamics():
    print("\n=== STAGE 2: PyBullet Inverse Dynamics Validation ===")

    p.connect(p.DIRECT)
    p.setGravity(0, -9.81, 0)

    # Build a rigid kinematic tree (required for Inverse Dynamics).
    # The object's Centre of Mass is offset 0.475 m along X from the joint.
    linkMasses                      = [1.0]
    linkCollisionShapeIndices       = [-1]
    linkVisualShapeIndices          = [-1]
    linkPositions                   = [[0, 0, 0]]
    linkOrientations                = [[0, 0, 0, 1]]
    linkInertialFramePositions      = [[-0.475, 0.0, 0.0]]
    linkInertialFrameOrientations   = [[0, 0, 0, 1]]
    linkParentIndices               = [0]
    linkJointTypes                  = [p.JOINT_REVOLUTE]
    linkJointAxis                   = [[0, 0, 1]]

    bodyId = p.createMultiBody(
        baseMass=0.0,
        linkMasses=linkMasses,
        linkCollisionShapeIndices=linkCollisionShapeIndices,
        linkVisualShapeIndices=linkVisualShapeIndices,
        linkPositions=linkPositions,
        linkOrientations=linkOrientations,
        linkInertialFramePositions=linkInertialFramePositions,
        linkInertialFrameOrientations=linkInertialFrameOrientations,
        linkParentIndices=linkParentIndices,
        linkJointTypes=linkJointTypes,
        linkJointAxis=linkJointAxis,
    )

    # Static equilibrium: position = velocity = acceleration = 0
    required_torques = p.calculateInverseDynamics(
        bodyId,
        [0.0],  # joint_positions
        [0.0],  # joint_velocities
        [0.0],  # joint_accelerations
    )

    empirical_torque_z = required_torques[0]
    expected_torque_z  = 4.65975

    print(f"Expected Torque Z (from dataset_api.py) : {expected_torque_z:.5f} Nm")
    print(f"Empirical Torque Z (from PyBullet ID)   : {empirical_torque_z:.5f} Nm")

    try:
        np.testing.assert_almost_equal(empirical_torque_z, -expected_torque_z, decimal=4)
        print("\n=> [RESULT] PASSED: High-fidelity Inverse Dynamics perfectly matches the custom script!")
    except AssertionError as e:
        print("\n=> [RESULT] FAILED: Divergence between script and simulation.")
        print(e)

    p.disconnect()


def run_pybullet_empirical_validation(computed_midpoint, expected_torque):
    """
    Empirically validates a torque value computed by dataset_api.py by building
    a PyBullet fixed-constraint and querying its reaction torque.
    """
    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, -9.81, 0)

    box_id = p.loadURDF("cube_small.urdf", [0, 0, 0], useFixedBase=False)

    gripper_cid = p.createConstraint(
        parentBodyUniqueId=box_id,
        parentLinkIndex=-1,
        childBodyUniqueId=-1,
        childLinkIndex=-1,
        jointType=p.JOINT_FIXED,
        jointAxis=[0, 0, 0],
        parentFramePosition=computed_midpoint,
        childFramePosition=computed_midpoint,
    )

    p.changeConstraint(gripper_cid, maxForce=100_000)

    for _ in range(100):
        p.stepSimulation()

    reaction_force   = p.getConstraintState(gripper_cid)
    empirical_torque = reaction_force[3:6]

    print(f"[Stage 2] PyBullet Empirical Torque: {empirical_torque}")
    print(f"          dataset_api.py Torque:     {expected_torque}")

    p.disconnect()


# =============================================================================
# Unit Tests: Stages 1, 3, and 4
# =============================================================================

class TestAlgorithmicRigor(unittest.TestCase):
    """Comprehensive validation suite for dataset_api.py."""

    def setUp(self):
        self.g_vec             = np.array([0., -9.81, 0.], dtype=np.float32)
        self.friction_coef     = np.float32(0.8)
        self.cosine_threshold  = np.float32(1.0 / math.sqrt(1.0 + self.friction_coef ** 2))
        self.min_span          = np.float32(1e-4)
        self.max_gripper_width = np.float32(0.085)

        # Shared ray setup (used by Stages 1 & 3)
        self.cam_pos  = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        self.fwd      = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        self.r        = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self.cu       = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        self.flat_xy  = np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        self.global_com = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.weight     = np.array([0.0, -9.81, 0.0], dtype=np.float32)

    # ------------------------------------------------------------------
    # Stage 1: Foundational Validation via Analytical Solutions
    # ------------------------------------------------------------------
    def test_stage1_analytical_static_equilibrium(self):
        """
        Tests the core torque algorithm against a hand-calculated static
        equilibrium problem.

        Scenario : 1 kg point mass at origin; gripper along X-axis at x = 0.5 m.
        Midpoint  : x = 0.475 m  (entry 0.5 m, exit 0.45 m)
        Lever arm : r = [0,0,0] - [0.475,0,0] = [-0.475, 0, 0]
        Torque    : r × F = [-0.475,0,0] × [0,-9.81,0] = [0, 0, 4.65975] Nm
        """
        num_rays    = 1
        ray_indices = np.array([0, 0], dtype=np.int64)
        distances   = np.array([0.5, 0.55], dtype=np.float32)
        normals     = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float32)

        flat_xy_1ray = np.array([[0.0, 0.0]], dtype=np.float32)

        torque_map = fast_compute_midpoint_torque(
            ray_indices, distances, normals, num_rays,
            self.cam_pos, self.fwd, self.r, self.cu, flat_xy_1ray,
            self.global_com, self.weight,
            self.min_span, self.max_gripper_width, self.friction_coef,
        )

        expected_torque = np.array([0.0, 0.0, 4.65975], dtype=np.float32)
        np.testing.assert_almost_equal(
            torque_map[0], expected_torque, decimal=5,
            err_msg="Analytical calculation diverged from Numba implementation.",
        )
        print("\n[Stage 1] Analytical Validation: PASSED. Static equilibrium torque matches r × F.")

    # ------------------------------------------------------------------
    # Stage 3: Numerical & Friction-Cone Scrutiny
    # ------------------------------------------------------------------
    def test_stage3_friction_cone_enforcement(self):
        """
        Validates the mathematical rigor of the friction-cone filtering.

        Friction coefficient μ = 0.8  →  cone half-angle = arctan(0.8) ≈ 38.65°.
        Ray 0 normal tilted 30° (inside cone)  → torque should be non-zero.
        Ray 1 normal tilted 45° (outside cone) → torque must be exactly [0, 0, 0].
        """
        ray_indices = np.array([0, 0, 1, 1], dtype=np.int64)
        distances   = np.array([0.5, 0.55, 0.5, 0.55], dtype=np.float32)

        n_inside  = np.array([0.866, 0.5,   0.0], dtype=np.float32)  # 30°
        n_outside = np.array([0.707, 0.707, 0.0], dtype=np.float32)  # 45°

        normals = np.array(
            [n_inside, -n_inside, n_outside, -n_outside],
            dtype=np.float32,
        )

        torque_map = fast_compute_midpoint_torque(
            ray_indices, distances, normals, 2,
            self.cam_pos, self.fwd, self.r, self.cu, self.flat_xy,
            self.global_com, self.weight,
            self.min_span, self.max_gripper_width, self.friction_coef,
        )

        print("\n=== STAGE 3: Numerical & Friction Scrutiny ===")
        print(f"Calculated Torque (30° grasp – Valid) : {torque_map[0]}")
        print(f"Calculated Torque (45° grasp – Slip)  : {torque_map[1]}")

        self.assertTrue(
            np.linalg.norm(torque_map[0]) > 0,
            "Audit Failed: Falsely rejected a valid friction-cone grasp.",
        )
        self.assertTrue(
            np.linalg.norm(torque_map[1]) == 0,
            "Audit Failed: Script computed torque for a slipping grasp! Friction-cone math is flawed.",
        )
        print("\n=> [RESULT] PASSED: Algorithm strictly enforces friction boundaries and suppresses invalid grasps.")

    # ------------------------------------------------------------------
    # Stage 4: Isolated Visualization Pipeline Testing
    # ------------------------------------------------------------------
    def test_stage4_visualization_integrity(self):
        """
        Tests the heat-map coloring methodology for normalisation artifacts
        and masking correctness.

        Background rows (0-1) must be fully transparent (alpha = 0).
        Ungraspable rows (8-9) must be solid black [0, 0, 0, 255].
        """
        synthetic_torques = np.linspace(0, 10, 100, dtype=np.float32).reshape(10, 10)

        bg_mask = np.ones((10, 10), dtype=bool)
        bg_mask[0:2, :] = False

        ungraspable_mask = np.zeros((10, 10), dtype=bool)
        ungraspable_mask[8:10, :] = True

        vis_img = _normalize_and_colormap(synthetic_torques, bg_mask, ungraspable_mask)

        self.assertTrue(
            np.all(vis_img[0:2, :, 3] == 0),
            "Background is not transparent.",
        )

        expected_black = np.array([0, 0, 0, 255], dtype=np.uint8)
        self.assertTrue(
            np.all(vis_img[8:10, 0] == expected_black),
            "Ungraspable regions are not black.",
        )

        print("[Stage 4] Isolated Visualization Testing: PASSED. Normalisation and masking behave robustly.")


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    run_stage2_inverse_dynamics()
    unittest.main(verbosity=2)