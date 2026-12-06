"""Test the archive inventory without requiring a dataset download."""
import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from room_explorer.audit_ocid import inventory


class OcidInventoryTests(unittest.TestCase):
    def test_matches_stems_within_sequence_and_view(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'fixture.tar.gz'
            names = ['top/seq01/rgb/a.png', 'top/seq01/depth/a.png',
                     'top/seq01/label/a.png', 'top/seq01/pcd/a.pcd',
                     'bottom/seq01/rgb/a.png', 'top/seq02/label/a.png']
            with tarfile.open(path, 'w:gz') as archive:
                for name in names:
                    member = tarfile.TarInfo('OCID-dataset/ARID20/table/' + name)
                    member.size = 1
                    archive.addfile(member, io.BytesIO(b'x'))
            frames, truncated = inventory(path)
        self.assertFalse(truncated)
        self.assertEqual(frames[('top', 'seq01', 'a')], {'rgb', 'depth', 'label', 'pcd'})
        self.assertEqual(frames[('bottom', 'seq01', 'a')], {'rgb'})
        self.assertEqual(frames[('top', 'seq02', 'a')], {'label'})


if __name__ == '__main__':
    unittest.main()
