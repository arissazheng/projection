import unittest

from room_explorer.reproduce_thin_support import mismatches


class ReproductionComparisonTests(unittest.TestCase):
    def test_matching_rows_preserve_empty_values_and_booleans(self):
        actual = [{'case': 'one', 'actual': '', 'exact': False}]
        expected = [{'case': 'one', 'actual': '', 'exact': 'False'}]
        self.assertEqual(mismatches(actual, expected), [])

    def test_detects_changed_and_missing_rows(self):
        actual = [{'case': 'two'}]
        expected = [{'case': 'one'}, {'case': 'three'}]
        self.assertEqual(mismatches(actual, expected), [1, 2])


if __name__ == '__main__':
    unittest.main()
