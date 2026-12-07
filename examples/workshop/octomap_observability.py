"""Transfer upstream OctoMap v1.10.0 to the frozen RGB-D point-probe protocol.

No ground-truth contact labels. Use the same anchors, image witnesses and query
locations for every method. OctoMap maps stride-sampled depth endpoints with
native log-odds updates; direct ray rules read the original depth windows. Free
means occupancy probability strictly below cutoff (OctoMap), or a residual
strictly above 0.015 m (direct rays). Absent voxels remain unknown (NaN).
"""
from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
import ctypes as ct
from pathlib import Path

import numpy as np
from tqdm import tqdm

from cross_sensor_observability import read_residual
from depth_observability import OFFSETS_MM, TOL, anchor_queries, scores, write_csv
from patch_observability import graspnet_frames, tum_frames
from room_explorer.support_ray_pilot import depth, observe


OCC_CUTOFFS = (.001, .17, .23, .27, .31, .35, .41, .45, .50)
RAY_METHODS = ('mean_tsdf', 'median_tsdf', 'two_clean_no_hit')


class OctoMap:
    def __init__(self, library):
        self.library = ct.CDLL(str(library.resolve()))
        self.call = self.library.score_octomap
        floats = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
        sizes = np.ctypeslib.ndpointer(dtype=np.uintp, flags='C_CONTIGUOUS')
        self.call.argtypes = (ct.c_double, floats, floats, sizes, floats, ct.c_size_t, floats)
        self.call.restype = None

    def query(self, resolution, origins, scans, points):
        if len(origins) != 4 or len(scans) != 4:
            raise ValueError('Exactly four ordered map input views required')
        cloud = np.ascontiguousarray(np.concatenate(scans), dtype=np.float32)
        counts = np.ascontiguousarray([len(c) for c in scans], dtype=np.uintp)
        query = np.ascontiguousarray(points, dtype=np.float32)
        output = np.empty((2, len(query)), dtype=np.float32)
        self.call(resolution, np.ascontiguousarray(origins, dtype=np.float32), cloud, counts, query, len(query), output)
        return output

    def smoke(self):
        # Analytic single-ray unit check, not part of the real-data benchmark.
        origins = np.repeat([[.003, .003, .003]], 4, axis=0)
        scans = [np.array([[.003, .003, 1.003]]) for _ in range(4)]
        q = [[.003, .003, .503], [.003, .003, 1.003], [.553, .553, .503]]
        values = self.query(.01, origins, scans, q)
        np.testing.assert_allclose(values[:, 0], [(.4/.6)**n / (1 + (.4/.6)**n) for n in (2, 4)], atol=1e-6)
        np.testing.assert_allclose(values[:, 1], [(.7/.3)**n / (1 + (.7/.3)**n) for n in (2, 4)], atol=1e-6)
        assert np.isnan(values[:, 2]).all()
        print('Upstream free/occupied/unknown smoke:', values.tolist(), flush=True)


def cloud(d, pose, k, stride):
    fx, fy, cx, cy = k
    v, u = np.mgrid[0:d.shape[0]:stride, 0:d.shape[1]:stride]
    z = d[v, u]
    good = (z >= .45) & (z <= 3.)
    v, u, z = v[good], u[good], z[good]
    xyz = np.column_stack(((u-cx)*z/fx, (v-cy)*z/fy, z))
    return xyz @ pose[3].T + pose[2]


def observe_inputs(points, witnesses, k, sensor, stride):
    if sensor is None:
        images = [depth(frame) for frame in witnesses]
        measurements = [observe(points, frame, depth_image=d, intrinsics=k) for frame, d in zip(witnesses, images)]
        scans = [cloud(d, frame, k, stride) for frame, d in zip(witnesses[:4], images[:4])]
        origins = [frame[2] for frame in witnesses[:4]]
    else:
        measurements = [read_residual(points, view) for view in witnesses]
        scans = [cloud(d, pose, kv, stride) for pose, d, kv, _ in witnesses[:4]]
        origins = [pose[2] for pose, _, _, _ in witnesses[:4]]
    residual, good = map(np.stack, zip(*measurements))
    return residual, good, origins, scans


def summarize(octo, residual, good, edge, ray_cutoffs):
    """Return raw counts with identical denominators for the matched methods."""
    for step, offset in enumerate(OFFSETS_MM):
        checks = residual[4:, step]
        expected = (np.abs(checks) <= .010) if offset == 0 else (checks > .010)
        crosschecked = (good[4:, step] & expected).all(axis=0)
        for i, views in enumerate((2, 4)):
            ray = scores(residual[:views, step], good[:views, step])
            descriptors = [('octomap', cutoff, octo[i, step], np.less) for cutoff in OCC_CUTOFFS]
            descriptors += [(name, cutoff, ray[name], np.greater) for name in RAY_METHODS for cutoff in ray_cutoffs]
            for region, region_mask in [('interior', ~edge), ('boundary', edge)]:
                for ref, mask in [('anchor', region_mask), ('crosschecked', region_mask & crosschecked)]:
                    for method, cutoff, values, predicate in descriptors:
                        eligible = np.isfinite(values)
                        yield (ref, region, method, views, cutoff, offset), np.array([
                            mask.sum(), (mask & eligible & predicate(values, cutoff)).sum(), (mask & eligible).sum()])


def run(dataset, scene, frames, octomap, args):
    counts = defaultdict(lambda: np.zeros(3, dtype=int))
    audits, arrays = [], []
    if args.limit_anchors:
        eligible = list(frames)
        ranks = np.linspace(0, len(eligible) - 1, min(len(eligible), args.limit_anchors), dtype=int)
        frames = (eligible[i] for i in ranks)
    for index, frame, d, k, witnesses, chosen, sensor in frames:
        points, edge = anchor_queries(d, frame, k)
        if not len(edge):
            continue
        residual, good, origins, scans = observe_inputs(points, witnesses, k, sensor, args.stride)
        res_shape = (6, len(OFFSETS_MM), len(edge))
        probability = octomap.query(args.resolution, origins, scans, points).reshape((2, *res_shape[1:]))
        for key, value in summarize(probability, residual.reshape(res_shape), good.reshape(res_shape), edge, args.ray_cutoffs):
            counts[key] += value
        audits.append(dict(scene=scene, anchor=index, queries=len(edge), boundary=int(edge.sum()),
                           witness_ids=','.join(map(str, chosen[:4])), check_ids=','.join(map(str, chosen[4:])),
                           stride_px=args.stride, resolution_m=args.resolution,
                           scan_counts=','.join(str(len(c)) for c in scans)))
        arrays.append(probability)
    if not arrays:
        raise ValueError(f'{scene} has no usable probes')
    np.savez_compressed(args.out / f'{scene}_occupancy.npz', p_occupied=np.concatenate(arrays, axis=2),
                        anchor_ids=[r['anchor'] for r in audits], anchor_queries=[r['queries'] for r in audits],
                        views=(2, 4), offsets_mm=OFFSETS_MM, resolution_m=args.resolution, stride_px=args.stride)
    results = [dict(dataset=dataset, scene=scene, reference=ref, region=region, method=method, views=views,
                    cutoff=cutoff, offset_mm=offset, queries=int(n), free=int(free), scoreable=int(scoreable))
               for (ref, region, method, views, cutoff, offset), (n, free, scoreable) in counts.items() if n]
    print(f'{scene}: {len(audits)} anchors; {sum(r["queries"] for r in audits):,} reference sites', flush=True)
    return results, audits


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', required=True, type=Path)
    parser.add_argument('--tum', nargs='*', type=Path, default=[])
    parser.add_argument('--graspnet', type=Path, help='GraspNet scenes folder')
    parser.add_argument('--refs', type=int, default=24)
    parser.add_argument('--stride', type=int, default=8)
    parser.add_argument('--limit-anchors', type=int, default=0,
                        help='Evenly space this many among protocol-qualified reference ranks')
    parser.add_argument('--full-ray-cutoffs', action='store_true')
    parser.add_argument('--table-name', default='workshop-published-occupancy-v1')
    parser.add_argument('--resolution', type=float, default=.01)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    if args.stride < 1 or args.resolution <= 0 or args.limit_anchors < 0:
        parser.error('Need positive depth stride and voxel size and a nonnegative anchor cap')
    args.ray_cutoffs = (.005, .010, TOL, .020, .025, .030, .040, .050, .060, .080, 1e6) if args.full_ray_cutoffs else (TOL,)
    octomap = OctoMap(args.library)
    octomap.smoke()
    args.out.mkdir(parents=True, exist_ok=True)
    scenes = [('TUM', p.name.removeprefix('rgbd_dataset_'), tum_frames(p, args.refs)) for p in args.tum]
    if args.graspnet is not None:
        scenes.extend(('GraspNet', f'graspnet_{sid}_{sensor}', graspnet_frames(args.graspnet / f'scene_{sid}', sensor))
                      for sid in ('0017', '0114') for sensor in ('kinect', 'realsense'))
    if not scenes:
        parser.error('Provide --tum or --graspnet')
    rows, audits = [], []
    for dataset, scene, frames in tqdm(scenes, desc='Mapping captures'):
        r, a = run(dataset, scene, frames, octomap, args)
        rows.extend(r)
        audits.extend(a)
    write_csv(args.out / 'occupancy_counts.csv', rows)
    write_csv(args.out / 'occupancy_anchor_audit.csv', audits)
    if args.capture:
        import qualia

        table = qualia.table(args.table_name, title=f'Upstream OctoMap and direct ray comparison, stride {args.stride}')
        keys = ('scene', 'reference', 'region', 'method', 'views', 'cutoff', 'offset_mm')
        for start in range(0, len(rows), 4000):
            batch = rows[start:start + 4000]
            receipt = await table.write(batch, row_ids=[':'.join(str(r[k]) for k in keys) for r in batch])
        print('occupancy_counts', receipt['claim_id'], len(rows))


if __name__ == '__main__':
    asyncio.run(main())
