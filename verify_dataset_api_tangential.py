import unittest

import numpy as np

from dataset_api import compute_single_contact_torque, fast_compute_single_point_field


class TestTangentialPerturbations(unittest.TestCase):
    def test_small_tangential_deflection_changes_torque_smoothly(self):
        com = np.array([0.0, 0.1, 0.0], dtype=np.float32)
        weight = np.array([0.0, -9.81, 0.0], dtype=np.float32)

        ideal_contact = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        deflected_contact = np.array([0.0, 0.0, 0.001], dtype=np.float32)

        ideal_torque = compute_single_contact_torque(ideal_contact, com, weight)
        deflected_torque = compute_single_contact_torque(deflected_contact, com, weight)

        np.testing.assert_allclose(ideal_torque, [0.0, 0.0, 0.0], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(deflected_torque, [-0.00981, 0.0, 0.0], rtol=1e-6, atol=1e-6)
        self.assertLess(np.linalg.norm(deflected_torque - ideal_torque), 0.02)

    def test_deflected_visible_hit_is_exported_not_rejected(self):
        com = np.array([0.0, 0.1, 0.0], dtype=np.float32)
        weight = np.array([0.0, -9.81, 0.0], dtype=np.float32)
        cam_pos = np.array([1.0, 0.0, 0.001], dtype=np.float32)
        fwd = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        r = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        cu = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        torque_map = fast_compute_single_point_field(
            np.array([0], dtype=np.int64),
            np.array([1.0], dtype=np.float32),
            1,
            cam_pos,
            fwd,
            r,
            cu,
            np.array([[0.0, 0.0]], dtype=np.float32),
            com,
            weight,
        )

        np.testing.assert_allclose(torque_map[0], [-0.00981, 0.0, 0.0], rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
