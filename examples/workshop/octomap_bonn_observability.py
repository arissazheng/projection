"""Query native OctoMap at independently selected Bonn laser-reference sites."""
from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from octomap_observability import OctoMap
from reference_bonn_validate import CX, CY, DEPTH_SCALE, DISTORTION, FX, FY


K = np.array([[FX, 0., CX], [0., FY, CY], [0., 0., 1.]])


def camera_cloud(depth, affine, stride, min_depth, max_depth):
    y, x = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    z = depth[y, x]
    good = (z >= min_depth) & (z <= max_depth)
    pixels = np.column_stack([x[good], y[good]]).astype(np.float64)
    undistorted = cv2.undistortPoints(pixels[:, None], K, np.asarray(DISTORTION)).reshape(-1, 2)
    xyz = np.column_stack([undistorted, np.ones(len(undistorted))]) * z[good, None]
    return xyz @ affine[:3, :3].T + affine[:3, 3]


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('library', type=Path)
    parser.add_argument('cutoffs', type=Path, help='Frozen TUM development policy CSV for stride 4')
    parser.add_argument('out', type=Path)
    parser.add_argument('--queries', type=Path, help='Defaults to coarse_queries.npz under root')
    parser.add_argument('--min-depth', type=float, default=.45)
    parser.add_argument('--max-depth', type=float, default=3.)
    parser.add_argument('--stride', type=int, default=4)
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    query_path = args.queries or args.root / 'coarse_queries.npz'
    with np.load(query_path) as f:
        p = f['query_xyz_m']
        anchor, first, second = (f['query_' + x].astype(str) for x in ('anchor', 'witness1', 'witness2'))
        region, labels, offset = f['query_region'].astype(str), f['query_label'].astype(str), f['query_offset_mm']
    assert len(p) and p.shape == (len(labels), 3) and np.isfinite(p).all()
    assert set(labels) <= {'surface', 'free'} and np.array_equal(labels == 'surface', offset == 0)
    assert np.all((anchor != first) & (anchor != second) & (first != second))
    root = args.root / 'rgbd_bonn_static_close_far'

    @lru_cache(maxsize=32)
    def witness(stamp):
        with Image.open(root / 'depth' / f'{stamp}.png') as src:
            depth = np.asarray(src, dtype=float) / DEPTH_SCALE
        with np.load(args.root / f'laser_depth_{stamp}.npz') as frame:
            affine = frame['camera_to_laser']
        # Keep the entire camera-to-laser similarity, including its scale.
        cloud = camera_cloud(depth, affine, args.stride, args.min_depth, args.max_depth)
        return affine[:3, 3], cloud

    batches = defaultdict(list)
    for i, pair in enumerate(zip(first, second)):
        batches[pair].append(i)
    library = OctoMap(args.library)
    library.smoke()
    prob = np.full(len(p), np.nan, dtype=np.float32)
    empty = np.empty((0, 3))
    for pair, ix in batches.items():
        (oa, a), (ob, b) = map(witness, pair)
        # The bridge reports native state after its first two scans separately.
        # Empty padding does not add measured endpoints to the two-view map.
        prob[ix] = library.query(.01, [oa, ob, ob, ob], [a, b, empty, empty], p[ix])[0]
    raw_cutoffs = pd.read_csv(args.cutoffs)
    rules = raw_cutoffs[(raw_cutoffs.method.eq('octomap')) & raw_cutoffs.views.eq(2)].set_index('region').cutoff
    rows = []
    for reg in sorted(set(region)):
        dev_reg = 'boundary' if reg.startswith('boundary_') else 'interior'
        for off in sorted(set(offset)):
            selected = (region == reg) & (offset == off)
            value = prob[selected]
            if not len(value):
                continue
            n = int(np.isfinite(value).sum())
            for policy, cutoff in [('default', .5), ('tum_dev_budget', float(rules[dev_reg]))]:
                rows.append(dict(dataset='Bonn', scene='bonn_static_close_far', region=reg, reference='laser_coarse',
                                 method='octomap_' + policy, views=2, cutoff=cutoff, offset_mm=int(off),
                                 queries=len(value), free=int((value < cutoff).sum()), scoreable=n,
                                 stride_px=args.stride))
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / 'bonn_octomap_counts.csv', index=False)
    np.savez_compressed(args.out / 'bonn_octomap_probabilities.npz', p_occupied=prob, stride_px=args.stride,
                        resolution_m=.01, min_optical_z_m=args.min_depth, max_optical_z_m=args.max_depth)
    frame = pd.DataFrame(rows)
    print(frame.assign(free_fraction=frame.free / frame.queries, scoreable_fraction=frame.scoreable / frame.queries).to_string(index=False))
    if args.capture:
        import qualia

        receipt = await qualia.table('workshop-bonn-native-octomap-v1', title='Native occupancy on coarse laser-reference queries').write(
            rows, row_ids=[f"{r['region']}:{r['method']}:{r['offset_mm']}:{r['stride_px']}" for r in rows])
        print(receipt['claim_id'])


if __name__ == '__main__':
    asyncio.run(main())
