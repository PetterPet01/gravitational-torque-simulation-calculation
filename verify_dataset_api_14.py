import unittest

import numpy as np

from dataset_api import compute_single_contact_torque, fast_compute_single_point_field


class TestAnalyticalGeneralizedTorque(unittest.TestCase):
    def test_single_surface_contact_matches_hand_calculation(self):
        com = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        weight = np.array([0.0, -9.81, 0.0], dtype=np.float32)
        contact_point = np.array([0.5, 0.0, 0.0], dtype=np.float32)

        torque = compute_single_contact_torque(contact_point, com, weight)

        np.testing.assert_allclose(torque, [0.0, 0.0, 4.905], rtol=1e-7, atol=1e-7)

    def test_pixel_tensor_is_same_formula_as_contact_point_api(self):
        ray_indices = np.array([0], dtype=np.int64)
        distances = np.array([0.5], dtype=np.float32)
        cam_pos = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        fwd = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        r = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        cu = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        flat_xy = np.array([[0.0, 0.0]], dtype=np.float32)
        com = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        weight = np.array([0.0, -9.81, 0.0], dtype=np.float32)

        torque_map = fast_compute_single_point_field(
            ray_indices,
            distances,
            1,
            cam_pos,
            fwd,
            r,
            cu,
            flat_xy,
            com,
            weight,
        )

        expected = compute_single_contact_torque([0.5, 0.0, 0.0], com, weight)
        np.testing.assert_allclose(torque_map[0], expected, rtol=1e-6, atol=1e-6)

    def test_average_of_two_single_contacts_equals_midpoint_contact(self):
        com = np.array([0.2, -0.1, 0.4], dtype=np.float64)
        weight = np.array([0.0, -9.81, 0.0], dtype=np.float64)
        point_a = np.array([0.5, 0.1, -0.2], dtype=np.float64)
        point_b = np.array([-0.1, 0.3, 0.6], dtype=np.float64)

        average_single = (
            compute_single_contact_torque(point_a, com, weight)
            + compute_single_contact_torque(point_b, com, weight)
        ) / 2.0
        midpoint_contact = compute_single_contact_torque((point_a + point_b) / 2.0, com, weight)

        np.testing.assert_allclose(average_single, midpoint_contact, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
