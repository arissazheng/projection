"""Deterministic fixtures for contact patch sampling and veto wiring."""
import unittest

import numpy as np

from room_explorer.contact_evidence import PatchEvidence
from room_explorer.contact_patch import interface_sites
from room_explorer.thin_support_pilot import local_graph


class ContactPatchTests(unittest.TestCase):
    def test_sites_are_in_overlap_at_proposed_height(self):
        xy = np.array([[.005, .005], [.006, .006], [.025, .005], [.005, .025], [.025, .025], [.04, .04]])
        box = np.array([[0, 0, 0], [.03, .03, .02]])
        sites = interface_sites(xy, tuple(box), .02)
        self.assertEqual(sites.shape, (4, 3))
        self.assertTrue((sites[:, :2] <= .03).all())
        np.testing.assert_allclose(sites[:, 2], .02)
        np.testing.assert_allclose(sites[0, :2], [.0055, .0055])
        self.assertEqual(interface_sites(xy[:2], box, .02).shape, (0, 3))

    def test_unknown_preserves_baseline_and_gap_skips_parent(self):
        x, y = np.meshgrid(np.linspace(0, .04, 6), np.linspace(0, .04, 6))
        xy = np.column_stack((x.ravel(), y.ravel()))
        points = {name: np.column_stack((xy, np.full(len(xy), z)))
                  for name, z in [('desk', 0), ('pad', .02), ('mouse', .022)]}
        boxes = {name: np.array([[0, 0, p[0, 2] - .001], [.04, .04, p[0, 2]]])
                 for name, p in points.items()}
        original, _ = local_graph(boxes, points)
        self.assertEqual(original['mouse'], 'pad')
        unknown = PatchEvidence('unknown', 0, 0, 1)
        self.assertEqual(local_graph(boxes, points, verify_patch=lambda *_: unknown)[0], original)

        def assess(xy, parent_box, height):
            return PatchEvidence('gap', 1, 0, 0) if height > .01 else unknown

        filtered, edges = local_graph(boxes, points, verify_patch=assess)
        self.assertEqual(filtered['mouse'], 'desk')
        rejected = next(row for row in edges if (row['child'], row['candidate']) == ('mouse', 'pad'))
        self.assertEqual(rejected['state'], 'gap')
        self.assertFalse(rejected['eligible'])


if __name__ == '__main__':
    unittest.main()
