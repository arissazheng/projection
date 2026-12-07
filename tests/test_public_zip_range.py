"""Test selective ZIP access without contacting the download host."""
import io
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from room_explorer.public_zip_range import RangeReader


class RangeReaderTests(unittest.TestCase):
    def setUp(self):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w') as archive:
            archive.writestr('scene/frame.rgb', bytes(range(200)))
            archive.writestr('scene/pose.txt', 'verified test payload')
        self.data = stream.getvalue()

    def response(self, args, *, wrong_range=False):
        start, end = map(int, args[args.index('--range')+1].split('-'))
        headers = Path(args[args.index('-D')+1])
        headers.write_text(f'content-range: bytes {start+int(wrong_range)}-{end}/{len(self.data)}\n')
        return self.data[start:end+1]

    @patch('room_explorer.public_zip_range.subprocess.check_output')
    def test_zip_member_and_cache(self, curl):
        curl.side_effect = self.response
        reader = RangeReader('https://example.invalid/archive.zip', len(self.data), len(self.data), block_size=64)
        with zipfile.ZipFile(reader) as archive:
            self.assertEqual(archive.read('scene/pose.txt'), b'verified test payload')
            calls = curl.call_count
            self.assertEqual(archive.read('scene/pose.txt'), b'verified test payload')
            self.assertEqual(curl.call_count, calls)

    @patch('room_explorer.public_zip_range.subprocess.check_output')
    def test_rejects_wrong_range_and_budget(self, curl):
        curl.side_effect = lambda args: self.response(args, wrong_range=True)
        bad = RangeReader('https://example.invalid/a.zip', len(self.data), 128, block_size=64)
        with self.assertRaisesRegex(ValueError, 'did not return'):
            bad.read(4)
        bounded = RangeReader('https://example.invalid/a.zip', len(self.data), 1, block_size=64)
        with self.assertRaisesRegex(ValueError, 'budget'):
            bounded.read(4)
        self.assertEqual(curl.call_count, 1)


if __name__ == '__main__':
    unittest.main()
