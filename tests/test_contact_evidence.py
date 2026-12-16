"""Controlled depth residuals test semantics, not field accuracy."""
import unittest

import numpy as np

from room_explorer.contact_evidence import classify_patch


class ContactEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.clean = np.ones((3, 4), dtype=bool)

    def test_contact_and_visible_gap(self):
        self.assertEqual(classify_patch(np.zeros((3, 4)), self.clean), ('contact', 0, 1, 0))
        self.assertEqual(classify_patch(np.full((3, 4), .03), self.clean), ('gap', 1, 0, 0))

    def test_occluded_missing_and_edge_samples_are_unknown(self):
        residual = np.array([[-.06] * 4, [np.nan] * 4, [.03] * 4])
        self.clean[2] = False
        self.assertEqual(classify_patch(residual, self.clean), ('unknown', 0, 0, 1))

    def test_conflicting_observations_do_not_vote(self):
        residual = np.full((3, 4), .03)
        residual[2] = 0
        self.assertEqual(classify_patch(residual, self.clean), ('unknown', 0, 0, 1))

    def test_conflicting_patch_regions_are_not_a_rejection(self):
        residual = np.full((3, 4), .03)
        residual[:, -1] = 0
        self.assertEqual(classify_patch(residual, self.clean), ('unknown', .75, .25, 0))

    def test_one_view_cannot_confirm_even_a_clear_gap(self):
        self.assertEqual(classify_patch(np.full((1, 4), .03), self.clean[:1]).state, 'unknown')


if __name__ == '__main__':
    unittest.main()
