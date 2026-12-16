"""Open a public ZIP by validated byte ranges instead of downloading the archive."""
from __future__ import annotations

import argparse
import io
import re
import subprocess
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path


class RangeReader(io.RawIOBase):
    def __init__(self, url, size, budget, block_size=1024*1024):
        self.url = url
        self.size = size
        self.budget = budget
        self.block_size = block_size
        self.position = 0
        self.downloaded = 0
        self.block = lru_cache(maxsize=12)(self._block)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = {0:0, 1:self.position, 2:self.size}[whence] + offset
        if self.position < 0:
            raise ValueError('Cannot seek before start')
        return self.position

    def _block(self, index):
        start = index*self.block_size
        end = min(start + self.block_size, self.size)-1
        length = end-start+1
        if self.downloaded + length > self.budget:
            raise ValueError('Archive byte budget exceeded')
        with tempfile.TemporaryDirectory() as folder:
            headers = Path(folder) / 'headers'
            data = subprocess.check_output(['curl', '-fsSL', '--max-time', '15', '--max-filesize', str(length),
                                            '--range', f'{start}-{end}', '-D', str(headers), self.url])
            matches = re.findall(r'^content-range:\s*bytes (\d+)-(\d+)/(\d+)\s*$',
                                 headers.read_text(), re.I | re.M)
        if len(data) != length or not matches or tuple(map(int, matches[-1])) != (start, end, self.size):
            raise ValueError(f'Host did not return the requested byte range {start}-{end}')
        self.downloaded += length
        return data

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.position+size)
        chunks = []
        while self.position < end:
            index, offset = divmod(self.position, self.block_size)
            count = min(end-self.position, self.block_size-offset)
            chunks.append(self.block(index)[offset:offset+count])
            self.position += count
        return b''.join(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url')
    parser.add_argument('size_bytes', type=int)
    parser.add_argument('--budget-mib', type=int, default=64)
    parser.add_argument('--match', required=True)
    parser.add_argument('--output-dir', type=Path, help='Write matched files here; otherwise only list them')
    args = parser.parse_args()
    reader = RangeReader(args.url, args.size_bytes, args.budget_mib*1024**2)
    with zipfile.ZipFile(reader) as archive:
        selected = [entry for entry in archive.infolist() if not entry.is_dir() and re.search(args.match, entry.filename)]
        if args.output_dir is not None:
            output = args.output_dir.resolve()
            if sum(entry.file_size for entry in selected) > args.budget_mib*1024**2:
                raise ValueError('Selected files exceed the total extraction size budget')
            for entry in selected:
                target = (output / entry.filename).resolve()
                if not target.is_relative_to(output) or target == output:
                    raise ValueError('Archive member leaves the selected output directory')
                if target.exists():
                    raise FileExistsError(target)
                data = archive.read(entry)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream:
                    stream.write(data)
                print(entry.filename, flush=True)
        else:
            for entry in selected:
                print(entry.filename)
    print(f'Downloaded {reader.downloaded} bytes')


if __name__ == '__main__':
    main()
