import unittest

import numpy as np

from dataset_api import (
    _normalize_and_colormap,
    compute_single_contact_torque,
    fast_compute_single_point_field,
)


class TestGeneralizedSingleContactTorque(unittest.TestCase):
    def setUp(self):
        self.com = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.weight = np.array([0.0, -9.81, 0.0], dtype=np.float32)
        self.cam_pos = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        self.fwd = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        self.r = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self.cu = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    def test_analytical_single_contact_static_moment(self):
        contact_point = np.array([0.5, 0.0, 0.0], dtype=np.float32)
        expected = np.array([0.0, 0.0, 4.905], dtype=np.float64)

        actual = compute_single_contact_torque(contact_point, self.com, self.weight)

        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-7)

    def test_ray_field_uses_first_visible_hit(self):
        ray_indices = np.array([0, 0, 1], dtype=np.int64)
        distances = np.array([0.5, 0.8, 0.25], dtype=np.float32)
        flat_xy = np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32)

        torque_map = fast_compute_single_point_field(
            ray_indices,
            distances,
            2,
            self.cam_pos,
            self.fwd,
            self.r,
            self.cu,
            flat_xy,
            self.com,
            self.weight,
        )

        expected_ray0 = compute_single_contact_torque([0.5, 0.0, 0.0], self.com, self.weight)
        expected_ray1 = compute_single_contact_torque([0.75, 0.0, 0.0], self.com, self.weight)

        np.testing.assert_allclose(torque_map[0], expected_ray0, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(torque_map[1], expected_ray1, rtol=1e-6, atol=1e-6)

    def test_torsional_component_is_preserved_as_raw_moment(self):
        com = np.array([0.0, 0.0, 2.0], dtype=np.float32)
        contact_point = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        expected = np.array([19.62, 0.0, 0.0], dtype=np.float64)

        actual = compute_single_contact_torque(contact_point, com, self.weight)

        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-7)

    def test_colormap_keeps_only_background_transparent(self):
        values = np.linspace(0.0, 10.0, 100, dtype=np.float32).reshape(10, 10)
        bg_mask = np.ones((10, 10), dtype=bool)
        bg_mask[0:2, :] = False

        image = _normalize_and_colormap(values, bg_mask)

        self.assertTrue(np.all(image[0:2, :, 3] == 0))
        self.assertTrue(np.all(image[2:, :, 3] == 255))


if __name__ == "__main__":
    unittest.main(verbosity=2)
