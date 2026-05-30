import unittest

import numpy as np

from dataset_api import compute_single_contact_torque, fast_compute_single_point_field


class TestGeneralizedRayFieldNumerics(unittest.TestCase):
    def setUp(self):
        self.com = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.weight = np.array([0.0, -9.81, 0.0], dtype=np.float32)
        self.cam_pos = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        self.fwd = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        self.r = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self.cu = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    def test_single_hit_is_enough_for_a_torque_value(self):
        torque_map = fast_compute_single_point_field(
            np.array([0], dtype=np.int64),
            np.array([0.5], dtype=np.float32),
            1,
            self.cam_pos,
            self.fwd,
            self.r,
            self.cu,
            np.array([[0.0, 0.0]], dtype=np.float32),
            self.com,
            self.weight,
        )

        np.testing.assert_allclose(torque_map[0], [0.0, 0.0, 4.905], rtol=1e-6, atol=1e-6)

    def test_off_axis_pixel_keeps_full_3d_moment(self):
        flat_xy = np.array([[0.0, 0.0], [0.0, 0.1]], dtype=np.float32)
        torque_map = fast_compute_single_point_field(
            np.array([0, 1], dtype=np.int64),
            np.array([0.5, 0.5], dtype=np.float32),
            2,
            self.cam_pos,
            self.fwd,
            self.r,
            self.cu,
            flat_xy,
            self.com,
            self.weight,
        )

        expected_center = compute_single_contact_torque([0.5, 0.0, 0.0], self.com, self.weight)
        expected_off_axis = compute_single_contact_torque([0.5, 0.0, 0.1], self.com, self.weight)

        np.testing.assert_allclose(torque_map[0], expected_center, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(torque_map[1], expected_off_axis, rtol=1e-6, atol=1e-6)
        self.assertNotEqual(float(torque_map[1, 0]), 0.0)

    def test_no_exit_or_width_filter_is_required(self):
        ray_indices = np.array([0, 0], dtype=np.int64)
        distances = np.array([0.5, 100.0], dtype=np.float32)

        torque_map = fast_compute_single_point_field(
            ray_indices,
            distances,
            1,
            self.cam_pos,
            self.fwd,
            self.r,
            self.cu,
            np.array([[0.0, 0.0]], dtype=np.float32),
            self.com,
            self.weight,
        )

        np.testing.assert_allclose(torque_map[0], [0.0, 0.0, 4.905], rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
