"""Analytic fixtures for contact-plane geometry; not benchmark observations."""
import unittest

import numpy as np

from room_explorer.contact_plane import fit_height_plane, graph


class ContactPlaneTests(unittest.TestCase):
    def test_flat_and_degenerate_patches(self):
        x, y = np.meshgrid(np.linspace(-.015, .015, 8), np.linspace(-.015, .015, 8))
        xy = np.column_stack((x.ravel(), y.ravel()))
        z = .04 + .1 * xy[:, 0] - .05 * xy[:, 1]
        patch = np.column_stack((xy, z))
        np.testing.assert_allclose(fit_height_plane(patch, np.zeros(2)), [.1, -.05, .04], atol=1e-12)
        patch[:, 0] = 0
        self.assertIsNone(fit_height_plane(patch, np.zeros(2)))

    def test_ranks_contact_and_rejects_floating_child(self):
        x, y = np.meshgrid(np.linspace(-.02, .02, 12), np.linspace(-.02, .02, 12))
        xy = np.column_stack((x.ravel(), y.ravel()))

        def surface(height):
            return np.column_stack((xy, np.full(len(xy), height)))

        points = {'desk': surface(0), 'tray': surface(.018), 'mug': surface(.019)}
        boxes = {name: np.array([[-.02, -.02, p[0, 2] - .004], [.02, .02, p[0, 2]]])
                 for name, p in points.items()}
        self.assertEqual(graph(boxes, points)[0]['mug'], 'tray')
        points['mug'] = surface(.065)
        boxes['mug'][:, 2] = [.061, .065]
        self.assertIsNone(graph(boxes, points)[0]['mug'])


if __name__ == '__main__':
    unittest.main()
