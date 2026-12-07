import importlib.util
import unittest

import numpy as np

from room_explorer.camera_geometry import backproject_depth


class BackprojectionTests(unittest.TestCase):
    def test_pinhole_uses_optical_axis_depth_and_supplied_intrinsics(self):
        depth = np.array([[0.0, 2.0, np.nan], [1.0, -1.0, 3.0]])
        intrinsics = np.array([[2.0, 0.0, 1.0], [0.0, 4.0, 0.0], [0.0, 0.0, 1.0]])
        pixels, points = backproject_depth(depth, intrinsics)
        np.testing.assert_array_equal(pixels, [[1, 0], [0, 1], [2, 1]])
        np.testing.assert_allclose(points, [[0, 0, 2], [-.5, .25, 1], [1.5, .75, 3]])

    def test_mask_excludes_pixels_and_empty_output_has_consistent_shapes(self):
        pixels, points = backproject_depth(np.ones((2, 2)), np.eye(3), mask=np.zeros((2, 2)))
        self.assertEqual(pixels.shape, (0, 2))
        self.assertEqual(points.shape, (0, 3))

    def test_rejects_bad_calibration_and_mask(self):
        with self.assertRaises(ValueError):
            backproject_depth(np.ones((2, 2)), [[1, .1, 0], [0, 1, 0], [0, 0, 1]])
        with self.assertRaises(ValueError):
            backproject_depth(np.ones((2, 2)), np.eye(3), mask=np.ones((1, 2)))
        with self.assertRaises(ValueError):
            backproject_depth(np.zeros((2, 2)), np.eye(3), distortion=[np.nan, 0, 0, 0])

    @unittest.skipUnless(importlib.util.find_spec('cv2'), 'optional OpenCV is not installed')
    def test_radial_distortion_projects_back_to_original_pixels(self):
        import cv2
        K = np.array([[8., 0., 3.], [0., 8., 2.], [0., 0., 1.]])
        distortion = np.array([.08, -.01, 0., 0., 0.])
        depth = np.full((5, 7), 2.0)
        mask = np.zeros_like(depth, dtype=bool)
        mask[0, 0] = mask[2, 5] = mask[4, 6] = True
        pixels, points = backproject_depth(depth, K, mask=mask, distortion=distortion)
        projected, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), K, distortion)
        np.testing.assert_allclose(projected.reshape(-1, 2), pixels, atol=1e-5)
        np.testing.assert_allclose(points[:, 2], 2.)


if __name__ == '__main__':
    unittest.main()
