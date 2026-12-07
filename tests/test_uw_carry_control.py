"""Geometric invariants for the UW replay adapter."""
import unittest

import numpy as np

from room_explorer.support_ray_pilot import observe
from room_explorer.uw_carry_control import INTRINSICS, alignment_checks, table_basis, world_cloud


class UWGeometryTests(unittest.TestCase):
    def test_metric_projection_round_trip(self):
        depth = np.ones((480, 640))
        view = (1, depth, np.array([.2, .3, .4]), np.eye(3))
        mask = np.zeros_like(depth, dtype=bool)
        mask[170, 410] = True
        point = world_cloud(view, mask)
        residual, clean = observe(point, view, depth_image=depth, intrinsics=INTRINSICS)
        np.testing.assert_allclose(residual, 0, atol=1e-12)
        self.assertTrue(clean.item())

    def test_table_normal_points_toward_camera(self):
        x, y = np.meshgrid(np.linspace(-.1, .1, 5), np.linspace(-.2, .2, 6))
        xy = np.column_stack((x.ravel(), y.ravel()))
        points = np.column_stack((xy, .6 + .15*xy[:, 1]))
        camera = np.zeros(3)
        origin, basis = table_basis(points, camera)
        np.testing.assert_allclose(((points-origin) @ basis)[:, 2], 0, atol=1e-12)
        self.assertGreater(((camera-origin) @ basis)[2], 0)

    def test_repeated_witness_camera_is_refused(self):
        depth = np.ones((480, 640))
        view = (1, depth, np.zeros(3), np.eye(3))
        with self.assertRaisesRegex(ValueError, 'separated witnesses'):
            alignment_checks(view, [view, view], np.array([[0, 0, 1.]]))


if __name__ == '__main__':
    unittest.main()
