"""Compact patches of measured-depth rays; labels are not physical contacts or gaps.

Every 24 reference pixels, sample a fixed non-overlapping 3x3 grid (spacing 2 px).
Require nine measured Z values in [0.45, 3] m, and stratify at 35 mm spread.
The grid may mix surfaces at boundaries: these are image-anchored ray patches,
not planar contact patches. Positive offsets shift each site along its own ray
by the same optical-axis Z decrement. Four common witness images score each
patch. The strict population requires each site's expected label and clean depth
in *both* disjoint check images (10 mm check tolerance/cutoff). The same 15 mm
site cutoff, 75% free and 25% contact patch thresholds are used by all methods.
Coverage is the fraction of all denominator patches classified free or contact.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from cross_sensor_observability import alignment_check, nearest, read_residual, read_sensor, separated
from depth_observability import NOMINAL, OFFSETS_MM, TOL, fused_statistics, ray_measurements, select_views, write_csv
from room_explorer.contact_evidence import classify_patch
from room_explorer.support_ray_pilot import depth, inputs


METHODS = ('mean_projective', 'median_projective', 'frozen_two_clean_patch')
REGIONS = ('interior', 'boundary_mixed')


def anchor_patches(d, frame, intrinsics):
    fx, fy, cx, cy = intrinsics
    center_v, center_u = np.mgrid[12:d.shape[0] - 12:24, 12:d.shape[1] - 12:24]
    delta_v, delta_u = np.mgrid[-2:3:2, -2:3:2]
    v = center_v.reshape(-1, 1) + delta_v.ravel()
    u = center_u.reshape(-1, 1) + delta_u.ravel()
    sample_depth = d[v, u]
    valid = (sample_depth.min(axis=1) >= .45) & (sample_depth.max(axis=1) <= 3.)
    z = sample_depth[valid].ravel()
    rays = np.column_stack(((u[valid].ravel() - cx) / fx, (v[valid].ravel() - cy) / fy, np.ones(len(z))))
    world = np.vstack([(rays * (z - offset / 1000)[:, None]) @ frame[3].T + frame[2] for offset in OFFSETS_MM])
    return world, np.ptp(sample_depth[valid], axis=1) >= .035


def fused_patch_states(fused):
    free = (fused > TOL).mean(axis=1)
    hit = (np.abs(fused) <= TOL).mean(axis=1)
    return np.where((free >= .75) & (hit == 0), 'gap', np.where((hit >= .25) & (free < .75), 'contact', 'unknown'))


def summarize_anchor(residual, clean, edge):
    counts, audit = {}, []
    for step, offset in enumerate(OFFSETS_MM):
        values = residual[:, step]
        valid = clean[:, step]
        expected = np.abs(values[4:]) <= .010 if offset == 0 else values[4:] > .010
        check = (valid[4:] & expected).all(axis=(0, 2))
        mean, median = fused_statistics(values[:4].reshape(4, -1), valid[:4].reshape(4, -1))
        states = (
            fused_patch_states(mean.reshape(-1, 9)),
            fused_patch_states(median.reshape(-1, 9)),
            np.array([classify_patch(v, q).state for v, q in zip(values[:4].transpose(1, 0, 2), valid[:4].transpose(1, 0, 2))]),
        )
        for region, mask in zip(REGIONS, (~edge, edge)):
            audit.append(dict(region=region, offset_mm=offset, anchor=int(mask.sum()), strict=int((mask & check).sum())))
            for reference, population in [('anchor', mask), ('strict_two_checks_all_sites', mask & check)]:
                for method, state in zip(METHODS, states):
                    counts[(reference, region, method, offset)] = np.array([
                        population.sum(), ((state == 'gap') & population).sum(),
                        ((state != 'unknown') & population).sum()], dtype=int)
    return counts, audit


def tum_frames(root, refs):
    poses = inputs(root)
    k = NOMINAL
    for i in tqdm(np.linspace(0, len(poses) - 1, refs + 2, dtype=int)[1:-1], desc=root.name):
        chosen = select_views(poses, i)
        if len(chosen) < 6:
            continue
        anchor = poses[i]
        witnesses = [poses[j] for j in chosen]
        yield int(i), anchor, depth(anchor), k, witnesses, chosen, None


def graspnet_frames(root, sensor):
    witness_sensor = {'kinect': 'realsense', 'realsense': 'kinect'}[sensor]
    anchors = read_sensor(root / sensor)
    witness = read_sensor(root / witness_sensor)
    for anchor in tqdm(anchors, desc=f'{root.name}/{sensor}'):
        pose, d, k, _ = anchor
        closest = nearest(pose, witness, 0.)
        chosen = separated(nearest(pose, witness, .035), 4)
        checks = separated(nearest(pose, [a for a in anchors if a[0][0] != pose[0]], .035), 2)
        if not (closest and chosen and checks):
            continue
        n, agree, median = alignment_check(anchor, closest[0])
        if n < 100 or agree < .40 or not median <= .015:
            continue
        frames = chosen + checks
        ids = [f'{cam}:{f[0][0]}' for cam, f in zip([witness_sensor] * 4 + [sensor] * 2, frames)]
        yield int(pose[0]), pose, d, k, frames, ids, witness_sensor


def run(scene, frames):
    counts, audit = defaultdict(lambda: np.zeros(3, dtype=int)), []
    for index, frame, d, k, witnesses, chosen, witness_sensor in frames:
        worlds, edge = anchor_patches(d, frame, k)
        if edge.size == 0:
            continue
        if witness_sensor is None:
            residual, clean = ray_measurements(worlds, witnesses, k)
        else:
            residual, clean = map(np.stack, zip(*(read_residual(worlds, w) for w in witnesses)))
        dims = (6, len(OFFSETS_MM), len(edge), 9)
        rows, checks = summarize_anchor(residual.reshape(dims), clean.reshape(dims), edge)
        for key, values in rows.items():
            counts[key] += values
        audit.extend(dict(scene=scene, anchor_id=index, witness_ids=','.join(map(str, chosen[:4])),
                          check_ids=','.join(map(str, chosen[4:])), **c) for c in checks)
    rows = [dict(scene=scene, reference=reference, region=region, method=method, offset_mm=offset,
                 patches=int(n), free=int(free), coverage=float(classified / n))
            for (reference, region, method, offset), (n, free, classified) in counts.items() if n]
    if not rows:
        raise ValueError(f'No usable patches in {scene}')
    return rows, audit


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tum', nargs='*', type=Path, default=[])
    parser.add_argument('--graspnet', type=Path, help='GraspNet scenes folder')
    parser.add_argument('--refs', type=int, default=32)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    scenes = [(p.name.removeprefix('rgbd_dataset_'), tum_frames(p, args.refs)) for p in args.tum]
    if args.graspnet:
        scenes.extend((f'graspnet_{sid}_{sensor}', graspnet_frames(args.graspnet / f'scene_{sid}', sensor))
                      for sid in ('0017', '0114') for sensor in ('kinect', 'realsense'))
    if not scenes:
        parser.error('Provide --tum or --graspnet')
    rows, audits = [], []
    for scene, frames in scenes:
        r, audit = run(scene, frames)
        rows.extend(r)
        audits.extend(audit)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / 'patch_counts.csv', rows)
    write_csv(args.out / 'patch_anchor_audit.csv', audits)
    if args.capture:
        import qualia

        receipt = await qualia.table('workshop-patch-observability-v1', title='Measured depth observability by patch').write(
            rows, row_ids=[':'.join(str(r[k]) for k in ('scene', 'reference', 'region', 'method', 'offset_mm')) for r in rows])
        print('patch_counts', receipt['claim_id'], receipt['row_count'])
        totals = defaultdict(Counter)
        for row in audits:
            key = (row['scene'], row['region'], row['offset_mm'])
            totals[key].update({k: row[k] for k in ('anchor', 'strict')})
        attrition = [dict(scene=s, region=r, offset_mm=o, anchor_patches=v['anchor'], strict_patches=v['strict'])
                     for (s, r, o), v in totals.items()]
        receipt = await qualia.table('workshop-patch-check-attrition-v1', title='Independent patch check attrition').write(
            attrition, row_ids=[':'.join(str(r[k]) for k in ('scene', 'region', 'offset_mm')) for r in attrition])
        print('attrition', receipt['claim_id'], receipt['row_count'])


if __name__ == '__main__':
    asyncio.run(main())
