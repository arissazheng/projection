"""Extract a deterministic subset of a Bonn RGB-D ZIP using HTTP byte ranges."""
import argparse
from functools import lru_cache
import io
import os
from urllib.request import Request, urlopen
from zipfile import ZipFile

from tqdm import tqdm

URL = 'https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/rgbd_bonn_static_close_far.zip'
BLOCK = 1024 * 1024


def fetch(first, last):
    headers = {'Range': f'bytes={first}-{last}', 'Accept-Encoding': 'identity'}
    with urlopen(Request(URL, headers=headers), timeout=45) as response:
        span = response.headers.get('Content-Range', '')
        expected = f'bytes {first}-{last}/'
        if response.status != 206 or not span.startswith(expected):
            raise ValueError(f'Expected {expected}, got HTTP {response.status} {span!r}')
        return response.read(), int(span[len(expected):])


class RemoteZip(io.RawIOBase):
    def __init__(self):
        self.pos = 0
        _, self.size = fetch(0, 0)
        self.blocks = lru_cache(maxsize=16)(self.block)

    def block(self, first):
        return fetch(first, min(first + BLOCK, self.size) - 1)[0]

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, buf):
        end = min(self.pos + len(buf), self.size)
        output = memoryview(buf).cast('B')
        n = 0
        while self.pos < end:
            first = self.pos // BLOCK * BLOCK
            length = min(first + BLOCK, end) - self.pos
            data = self.blocks(first)
            output[n:n + length] = data[self.pos - first:self.pos - first + length]
            self.pos += length
            n += length
        return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='data/public_workshop/bonn_reference')
    parser.add_argument('--sample-size', type=int, default=12)
    args = parser.parse_args()
    with RemoteZip() as remote, ZipFile(remote) as archive:
        files = [item.filename for item in archive.infolist() if not item.is_dir()]
        depth = sorted(name for name in files if '/depth/' in name and name.endswith('.png'))
        rgb = sorted(name for name in files if '/rgb/' in name and name.endswith('.png'))
        print(f'Archive entries: {len(files)}; depth frames: {len(depth)}; RGB frames: {len(rgb)}')
        if not depth or not rgb:
            raise ValueError(f'Unexpected archive paths: {files[:10]}')
        meta = [name for name in files if name.endswith('.txt')]
        print('Metadata:', meta)
        selected = [(len(depth) - 1) * i // (args.sample_size - 1) for i in range(args.sample_size)]
        rgb_times = [(float(os.path.basename(name)[:-4]), name) for name in rgb]
        process = list(meta)
        for i in selected:
            depth_path = depth[i]
            time = float(os.path.basename(depth_path)[:-4])
            _, rgb_path = min(rgb_times, key=lambda stamp: abs(stamp[0] - time))
            process.extend([depth_path, rgb_path])
        for name in tqdm(dict.fromkeys(process), desc='Extracting Bonn sample'):
            archive.extract(name, args.output)


if __name__ == '__main__':
    main()
