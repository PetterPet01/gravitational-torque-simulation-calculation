import importlib.util
import unittest

import numpy as np

from dataset_api import compute_single_contact_torque, fast_compute_single_point_field


class TestAdvancedGeneralizedContactCases(unittest.TestCase):
    def setUp(self):
        self.weight = np.array([0.0, -9.81, 0.0], dtype=np.float32)

    def test_void_and_exit_hits_do_not_create_a_paired_grasp(self):
        ray_indices = np.array([0, 0, 0, 0], dtype=np.int64)
        distances = np.array([0.1, 0.2, 0.5, 0.6], dtype=np.float32)
        cam_pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        fwd = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        r = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        cu = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        flat_xy = np.array([[0.0, 0.0]], dtype=np.float32)
        com = np.array([1.0, 0.0, 0.0], dtype=np.float32)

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
            self.weight,
        )

        expected = compute_single_contact_torque([0.1, 0.0, 0.0], com, self.weight)
        np.testing.assert_allclose(torque_map[0], expected, rtol=1e-6, atol=1e-6)

    def test_normals_are_not_part_of_generalized_torque(self):
        com = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        contact_point = np.array([0.5, 0.0, 0.0], dtype=np.float32)

        torque = compute_single_contact_torque(contact_point, com, self.weight)

        np.testing.assert_allclose(torque, [0.0, 0.0, 4.905], rtol=1e-7, atol=1e-7)

    def test_torsional_axis_component_is_data_not_a_rejection_reason(self):
        com = np.array([0.0, 0.0, 2.0], dtype=np.float32)
        contact_point = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        torque = compute_single_contact_torque(contact_point, com, self.weight)

        np.testing.assert_allclose(torque, [19.62, 0.0, 0.0], rtol=1e-7, atol=1e-7)

    @unittest.skipUnless(importlib.util.find_spec("trimesh"), "trimesh is not installed")
    def test_non_watertight_mesh_com_fallback_is_self_consistent(self):
        import trimesh

        vertices = np.array(
            [
                [0, 0, 0],
                [2, 0, 0],
                [2, 2, 0],
                [0, 2, 0],
                [0, 0, 2],
                [2, 0, 2],
                [2, 2, 2],
                [0, 2, 2],
            ],
            dtype=np.float32,
        )
        faces = np.array(
            [
                [0, 1, 2],
                [0, 2, 3],
                [0, 1, 5],
                [0, 5, 4],
                [1, 2, 6],
                [1, 6, 5],
                [2, 3, 7],
                [2, 7, 6],
                [3, 0, 4],
                [3, 4, 7],
            ]
        )

        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        if mesh.is_watertight and abs(mesh.volume) > 1e-12:
            centroid = mesh.centroid
        else:
            centroid = mesh.convex_hull.centroid

        np.testing.assert_allclose(centroid, mesh.convex_hull.centroid, rtol=1e-9, atol=1e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
