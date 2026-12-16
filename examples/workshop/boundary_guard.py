"""Matched free-space guard inspired by IDSet-3D, not its benchmark reproduction."""
import argparse
import asyncio
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter
from tqdm import tqdm

from depth_observability import OFFSETS_MM, TOL, anchor_queries
from hilo_observability import ANCHORS, SCENES, make_queries, read_scene, render_depth
from patch_observability import graspnet_frames, tum_frames
from room_explorer.support_ray_pilot import depth, observe


def sensor_records(root, scenes, refs):
    streams = [(p.name.removeprefix('rgbd_dataset_'), tum_frames(p, refs)) for p in scenes]
    streams += [(f'graspnet_{s}_{sensor}', graspnet_frames(root / f'scene_{s}', sensor))
                for s in ('0017', '0114') for sensor in ('kinect', 'realsense')]
    for scene, frames in streams:
        for _, pose, d, k, views, _, sensor in frames:
            q, edge = anchor_queries(d, pose, k)
            neighbors = [(v, depth(v), k) for v in views[:4]] if sensor is None else [v[:3] for v in views[:4]]
            yield scene, 'sensor_reference', q, edge, neighbors


def mesh_records(root):
    for scene in SCENES:
        mesh, views = read_scene(root, scene)
        for arc in ANCHORS:
            pose, d, k = views[arc]
            q, edge, checked, delta = make_queries(render_depth(mesh, views[arc]), d, pose, k)
            core = ~edge
            if core.sum() < 100 or np.median(abs(delta[core])) > .020 or checked[core].mean() < .65:
                continue
            others = [views[(arc + shift) % 8] for shift in (1, -1, 2, -2)]
            yield scene, 'fitted_mesh', q, edge, others


def vote_masks(q, view):
    pose, d, k = view
    r, clean = observe(q, pose, depth_image=d, intrinsics=k)
    center = clean & (r > TOL)
    hit = clean & (abs(r) <= TOL)
    methods = {'center_only': center}
    for size in (3, 5):
        min_valid = minimum_filter(np.where(d > 0, d, 1e6), size=size)
        near, _ = observe(q, pose, depth_image=min_valid, intrinsics=k)
        valid_window = minimum_filter((d > 0).astype(np.uint8), size=size)
        filled, _ = observe(q, pose, depth_image=np.where(valid_window, d, 0), intrinsics=k)
        methods[f'min_{size}'] = center & (near > TOL)
        methods[f'complete_{size}'] = center & np.isfinite(filled)
        methods[f'min_complete_{size}'] = methods[f'min_{size}'] & methods[f'complete_{size}']
    return methods, hit


def accumulate(records):
    totals = defaultdict(lambda: np.zeros(3, dtype=int))
    for scene, ref, q, edge, views in records:
        if not len(edge):
            continue
        evaluated = [vote_masks(q, view) for view in views]
        hits = np.stack([v[1] for v in evaluated])
        shape = (len(OFFSETS_MM), len(edge))
        for n in (2, 4):
            conflict = hits[:n].any(axis=0)
            reference_calls = ((np.stack([v[0]['center_only'] for v in evaluated[:n]]).sum(axis=0) >= 2) & ~conflict).reshape(shape)
            for method in evaluated[0][0]:
                potential = np.stack([v[0][method] for v in evaluated[:n]]).sum(axis=0) >= 2
                verdict = (potential & ~conflict).reshape(shape)
                assert not (verdict & ~reference_calls).any()
                for region, mask in [('boundary', edge), ('interior', ~edge)]:
                    for target, subset in [('surface', [0]), ('offset', list(range(2, 6)))]:
                        m = verdict[subset][:, mask]
                        p = potential.reshape(shape)[subset][:, mask]
                        totals[scene, ref, n, method, region, target] += (m.size, m.sum(), p.sum())
    cols = ['scene', 'reference', 'views', 'method', 'region', 'target']
    data = pd.DataFrame([(*k, *map(int, v)) for k, v in totals.items()], columns=cols + ['queries', 'free', 'potential'])
    assert (data.free <= data.potential).all() and (data.potential <= data.queries).all()
    data['free_rate'] = data.free / data.queries
    data['two_vote_rate_before_hit_check'] = data.potential / data.queries
    return data, cols


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tum', type=Path, nargs='+', required=True)
    p.add_argument('--graspnet', type=Path, required=True)
    p.add_argument('--hilo', type=Path, required=True)
    p.add_argument('--refs', type=int, default=64)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--capture', action='store_true')
    args = p.parse_args()
    data, keys = accumulate(tqdm(sensor_records(args.graspnet, args.tum, args.refs), desc='Sensor-reference anchors'))
    mesh, _ = accumulate(tqdm(mesh_records(args.hilo), desc='Mesh-reference anchors'))
    data = pd.concat([data, mesh], ignore_index=True)
    data.to_csv(args.out, index=False)
    if args.capture:
        import qualia
        receipt = await qualia.table('workshop-boundary-guard-v1', title='Foreground guard error and detection on matched rays').write(data.to_dict('records'), row_ids=data[keys].astype(str).agg(':'.join, axis=1).tolist())
        print(receipt['claim_id'], receipt['row_count'])


if __name__ == '__main__':
    asyncio.run(main())
