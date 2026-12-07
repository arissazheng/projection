import unittest

from room_explorer.support_review import preview_move, resolve_move


class SupportReviewTests(unittest.TestCase):
    def setUp(self):
        self.graph = {'desk': None, 'tray': 'desk', 'cup': 'tray', 'lid': 'cup', 'bowl': 'desk'}
        self.evidence = [dict(child='cup', candidate='tray', state='unknown'),
                         dict(child='lid', candidate='cup', state='contact')]

    def test_no_choices_preserve_the_move_and_other_branch_not_prompted(self):
        preview = preview_move(self.graph, self.evidence, 'tray')
        self.assertEqual([link.child for link in preview.review_links], ['cup'])
        self.assertEqual(resolve_move(self.graph, preview, {}), {'cup', 'lid'})
        self.assertEqual(resolve_move(self.graph, preview, {'cup': True}), {'cup', 'lid'})

    def test_rejection_leaves_child_and_descendants_without_mutating_graph(self):
        preview = preview_move(self.graph, self.evidence, 'tray')
        self.assertEqual(resolve_move(self.graph, preview, {'cup': False}), set())
        self.assertEqual(self.graph['cup'], 'tray')
        with self.assertRaises(ValueError):
            resolve_move(self.graph, preview, {'lid': False})

    def test_stale_subtree_is_rejected_even_if_carry_set_unchanged(self):
        preview = preview_move(self.graph, self.evidence, 'tray')
        with self.assertRaises(ValueError):
            resolve_move({**self.graph, 'lid': 'tray'}, preview, {'cup': False})

    def test_gap_edges_cannot_be_reviewed_as_preserved(self):
        with self.assertRaises(ValueError):
            preview_move(self.graph, [dict(child='cup', candidate='tray', state='gap')], 'tray')
