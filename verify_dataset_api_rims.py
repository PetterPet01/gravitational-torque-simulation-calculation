import unittest

import numpy as np

from dataset_api import compute_single_contact_torque, fast_compute_single_point_field


class TestRimAndChamferGeneralizedContacts(unittest.TestCase):
    def setUp(self):
        self.com = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.weight = np.array([0.0, -9.81, 0.0], dtype=np.float32)

    def test_diagonal_chamfer_contact_produces_raw_moment(self):
        contact_point = np.array([0.035, -0.035, 0.0], dtype=np.float32)

        torque = compute_single_contact_torque(contact_point, self.com, self.weight)

        self.assertGreater(np.linalg.norm(torque), 0.0)
        np.testing.assert_allclose(torque, [0.0, 0.0, 0.34335], rtol=1e-6, atol=1e-6)

    def test_large_diagonal_exit_distance_does_not_filter_visible_contact(self):
        ray_dir = np.array([-0.70710677, 0.70710677, 0.0], dtype=np.float32)
        cam_pos = np.array([0.035, -0.035, 0.0], dtype=np.float32)
        r = np.array([0.70710677, 0.70710677, 0.0], dtype=np.float32)
        cu = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        torque_map = fast_compute_single_point_field(
            np.array([0, 0], dtype=np.int64),
            np.array([0.0, 0.25], dtype=np.float32),
            1,
            cam_pos,
            ray_dir,
            r,
            cu,
            np.array([[0.0, 0.0]], dtype=np.float32),
            self.com,
            self.weight,
        )

        expected = compute_single_contact_torque(cam_pos, self.com, self.weight)
        np.testing.assert_allclose(torque_map[0], expected, rtol=1e-6, atol=1e-6)

    def test_many_small_rim_points_all_receive_vectors(self):
        angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
        points = np.stack(
            [
                0.04 * np.cos(angles),
                np.full_like(angles, -0.02),
                0.04 * np.sin(angles),
            ],
            axis=1,
        )

        torques = compute_single_contact_torque(points, self.com, self.weight)
        magnitudes = np.linalg.norm(torques, axis=1)

        self.assertEqual(torques.shape, (64, 3))
        self.assertTrue(np.all(np.isfinite(torques)))
        self.assertTrue(np.all(magnitudes > 0.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
