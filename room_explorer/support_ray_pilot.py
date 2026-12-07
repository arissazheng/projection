"""CPU signal check on TUM RGB-D freiburg1_desk, not a support-edge benchmark.

Reference depths are excluded from verification. Probe reference surface pixels and points
2/4/6 cm in front of them along the held-out camera ray. These are controlled test
locations in a real measured scene, not measured object contacts or literal vertical gaps.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from tqdm import tqdm

# TUM RGB-D Freiburg 1 calibration; depth PNGs already registered to RGB.
FX, FY, CX, CY = 517.3, 516.5, 318.6, 255.3
TOL = 0.015
OFFSETS = (0, 20, 40, 60)


def inputs(root):
    pose_rows = np.loadtxt(root / 'groundtruth.txt')
    pairs = []
    depth_rows = (line.split() for line in (root / 'depth.txt').read_text().splitlines()
                  if line.strip() and not line.lstrip().startswith('#'))
    for stamp, filename in depth_rows:
        t = float(stamp)
        j = np.argmin(abs(pose_rows[:, 0] - t))
        if abs(pose_rows[j, 0] - t) <= .02:
            _, x, y, z, *quat = pose_rows[j]
            pairs.append((t, root / filename, np.array([x, y, z]), Rotation.from_quat(quat).as_matrix()))
    if len(pairs) < 20:
        raise ValueError('Insufficient depth frames with motion capture poses')
    return pairs


def depth(frame):
    return np.asarray(Image.open(frame[1]), dtype=float) / 5000


def chosen_views(pairs, ref):
    # Exactly the same evidence budget for multi-view variants. Pick distinct camera positions.
    ordered = sorted((x for x in pairs if .12 <= abs(x[0] - ref[0]) <= 2.0
                      and .035 <= np.linalg.norm(x[2] - ref[2]) <= .28),
                     key=lambda x: abs(x[0] - ref[0]))
    selected = []
    for view in ordered:
        if all(np.linalg.norm(view[2] - prev[2]) >= .035 for prev in selected):
            selected.append(view)
        if len(selected) == 4:
            return selected
    return []


def observe(points, frame, *, depth_image=None, intrinsics=(FX, FY, CX, CY)):
    fx, fy, cx, cy = intrinsics
    p = (points - frame[2]) @ frame[3]
    z = p[:, 2]
    u = np.rint(fx * p[:, 0] / np.maximum(z, 1e-6) + cx).astype(int)
    v = np.rint(fy * p[:, 1] / np.maximum(z, 1e-6) + cy).astype(int)
    d = depth(frame) if depth_image is None else depth_image
    inside = (u > 0) & (u < d.shape[1] - 1) & (v > 0) & (v < d.shape[0] - 1) & (z > 0)
    u, v = np.clip(u, 1, d.shape[1] - 2), np.clip(v, 1, d.shape[0] - 2)
    patch = np.stack([d[v + dy, u + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    center = patch[4]
    well_behaved = (patch.min(0) > 0) & (np.ptp(patch, axis=0) < .035)
    valid = inside & (center > 0)
    return np.where(valid, center - z, np.nan), valid & well_behaved


def decisions(points, views):
    observations = [observe(points, frame) for frame in views]
    residual, smooth = map(np.stack, zip(*observations))
    free = residual > TOL
    hit = abs(residual) <= TOL
    # A depth return substantially closer than the probe provides no evidence about it.
    any_seen = (free | hit).any(0)
    robust_free = (free & smooth).sum(0)
    robust_hit = (hit & smooth).sum(0)
    return {
        'single_view': np.where(free[0], 1, np.where(hit[0], 0, -1)),
        'any_free': np.where(free.any(0), 1, np.where(any_seen, 0, -1)),
        'fused_vote': np.where(free.sum(0) > hit.sum(0), 1, np.where(any_seen, 0, -1)),
        'two_clean_views': np.where((robust_free >= 2) & (robust_hit == 0), 1,
                                    np.where((robust_hit >= 2) & (robust_free == 0), 0, -1)),
    }


def run(root, reference_count):
    pairs = inputs(root)
    t0 = time.perf_counter()
    records = []
    indices = np.linspace(0, len(pairs) - 1, reference_count + 2, dtype=int)[1:-1]
    for i in tqdm(indices, desc='Held-out frames'):
        ref = pairs[i]
        views = chosen_views(pairs, ref)
        if not views:
            continue
        d = depth(ref)
        v, u = np.mgrid[12:d.shape[0]-12:8, 12:d.shape[1]-12:8]
        z = d[v, u]
        patch = np.stack([d[v + dy, u + dx] for dy in (-2, 0, 2) for dx in (-2, 0, 2)])
        valid = (z >= .45) & (z <= 3) & (patch.min(0) > 0)
        edge = np.ptp(patch, axis=0)[valid] > .05
        z = z[valid]
        unit = np.column_stack(((u[valid]-CX)/FX, (v[valid]-CY)/FY, np.ones(len(z))))
        for offset in OFFSETS:
            points = (unit * (z - offset / 1000)[:, None]) @ ref[3].T + ref[2]
            for method, pred in decisions(points, views).items():
                for name, region in [('interior', ~edge), ('depth_edge', edge)]:
                    p = pred[region]
                    records.append(dict(frame=int(i), frame_time=float(ref[0]), method=method, region=name,
                                        offset_mm=offset, probes=len(p), free=int((p == 1).sum()),
                                        surface=int((p == 0).sum()), unknown=int((p == -1).sum())))
    if not records:
        raise ValueError('No reference frames had four separated verification views')
    print(f'{len({r["frame"] for r in records})} usable reference frames; finished in {time.perf_counter()-t0:.2f}s')
    return records


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--frames', type=int, default=24)
    parser.add_argument('--no-capture', action='store_true')
    args = parser.parse_args()
    rows = run(args.root, args.frames)
    with args.out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name in sorted({r['region'] for r in rows}):
        for method in sorted({r['method'] for r in rows}):
            values = []
            for offset in OFFSETS:
                group = [r for r in rows if (r['region'], r['method'], r['offset_mm']) == (name, method, offset)]
                n = sum(r['probes'] for r in group)
                values.append(f'{offset} mm: free {sum(r["free"] for r in group)/n:.1%}, unknown {sum(r["unknown"] for r in group)/n:.1%} (n={n})')
            print(f'{name}, {method}: ' + '; '.join(values))
    if not args.no_capture:
        import qualia
        table = qualia.table('tum-support-ray-pilot', title='Held-out TUM desk depth probes', replace_own=True)
        print(await table.write(rows, row_ids=[f'{r["frame"]}:{r["method"]}:{r["region"]}:{r["offset_mm"]}' for r in rows]))


if __name__ == '__main__':
    asyncio.run(main())
