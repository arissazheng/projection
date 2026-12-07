"""Real RGB-D ray probes, not physical support labels. Run from workspace root.

PYTHONPATH=projection-pilot python analysis/workshop/depth_observability.py --help
"""
import argparse
import asyncio
import csv
from pathlib import Path

import numpy as np
from tqdm import tqdm

from room_explorer.support_ray_pilot import depth, inputs, observe

NOMINAL = (525.0, 525.0, 319.5, 239.5)
SESSION = {
    'freiburg1': (517.3, 516.5, 318.6, 255.3),
    'freiburg2': (520.9, 521.0, 325.1, 249.7),
    'freiburg3': (535.4, 539.2, 320.1, 247.6),
}
OFFSETS_MM = (0, 10, 20, 30, 40, 60)
TOL = 0.015
THRESHOLDS_MM = (5, 10, 15, 20, 25, 30, 40, 50, 60, 80)


def select_views(pairs, anchor_index, limit=6, separation=.035):
    ref = pairs[anchor_index]
    eligible = []
    for i, view in enumerate(pairs):
        dt = abs(view[0] - ref[0])
        if not .10 <= dt <= 3:
            continue
        dist = np.linalg.norm(view[2] - ref[2])
        # Select by timestamps and poses only; no depth or prediction enters.
        if separation <= dist <= .28 and view[3][:, 2] @ ref[3][:, 2] >= .9:
            eligible.append((dt, i))
    chosen = []
    for _, i in sorted(eligible):
        if all(np.linalg.norm(pairs[i][2] - pairs[j][2]) >= separation for j in chosen):
            chosen.append(i)
            if len(chosen) == limit:
                break
    return chosen


def anchor_queries(d, frames, k, step=8):
    fx, fy, cx, cy = k
    v, u = np.mgrid[12:d.shape[0]-12:step, 12:d.shape[1]-12:step]
    patch = np.stack([d[v+dv, u+du] for dv in (-2, 0, 2) for du in (-2, 0, 2)])
    valid = (patch.min(axis=0) >= .45) & (patch.max(axis=0) <= 3.0)
    edge = np.ptp(patch, axis=0)[valid] >= .035
    z = d[v, u][valid]
    directions = np.column_stack(((u[valid]-cx)/fx, (v[valid]-cy)/fy, np.ones(len(z))))
    # Set label geometry by samples on and in front of real reference returns.
    points = np.vstack([(directions * (z - offset/1000)[:, None]) @ frames[3].T + frames[2]
                        for offset in OFFSETS_MM])
    return points, edge


def ray_measurements(points, frames, k):
    return tuple(map(np.stack, zip(*(observe(points, f, intrinsics=k) for f in frames))))


def fused_statistics(residual, clean):
    # Behind a measured surface by >15 mm is occluded, rather than evidence
    # about this site. Fuse the truncated remaining projective distances.
    valid = clean & (residual >= -TOL)
    clipped = np.clip(residual, -TOL, .100)
    counts = valid.sum(axis=0)
    mean = np.divide(np.where(valid, clipped, 0).sum(axis=0), counts,
                     out=np.full(residual.shape[1], np.nan), where=counts > 0)
    ordered = np.sort(np.where(valid, clipped, np.inf), axis=0)
    n = np.arange(len(counts))
    median = (ordered[np.maximum((counts-1)//2, 0), n] + ordered[counts//2, n]) / 2
    median[counts == 0] = np.nan
    return mean, median


def scores(residual, clean):
    mean, median = fused_statistics(residual, clean)
    admissible = clean & (residual >= -TOL)
    single = np.where(admissible[0], residual[0], np.nan)
    values = np.where(admissible, residual, -np.inf)
    maximum = values.max(axis=0)
    maximum[~np.isfinite(maximum)] = np.nan
    output = {'single': single, 'any_clean': maximum, 'mean_tsdf': mean, 'median_tsdf': median}
    if len(residual) >= 2:
        second = np.sort(values, axis=0)[-2]
        has_hit = (clean & (np.abs(residual) <= TOL)).any(axis=0)
        output['two_clean_no_hit'] = np.where(np.isfinite(second) & ~has_hit, second, np.nan)
    return output


def summarize(score, mask, cutoff):
    s = score[mask]
    eligible = np.isfinite(s)
    return int(mask.sum()), int((s > cutoff).sum()), int(eligible.sum())


def probe_rows(residual, clean, edge, scene, role, anchor, calibration):
    """Score two nested witness budgets; keep extra views out of every method."""
    rows = []
    for offset_i, offset in enumerate(OFFSETS_MM):
        checks = residual[4:, offset_i]
        agreeing = (np.abs(checks) <= .010) if offset == 0 else (checks > .010)
        check = (clean[4:, offset_i] & agreeing).all(axis=0)
        for views in (2, 4):
            methods = scores(residual[:views, offset_i], clean[:views, offset_i])
            for method, score in methods.items():
                for region, mask in [('interior', ~edge), ('boundary', edge)]:
                    for reference, population in [('anchor', mask), ('crosschecked', mask & check)]:
                        for mm in THRESHOLDS_MM:
                            n, free, scoreable = summarize(score, population, mm / 1000)
                            rows.append(dict(scene=scene, role=role, anchor=anchor, calibration=calibration,
                                             region=region, reference=reference, offset_mm=offset, views=views,
                                             method=method, threshold_mm=mm, queries=n, free=free,
                                             scoreable=scoreable))
    return rows


def run(root, role, reference_count, calibration, separation):
    pairs = inputs(root)
    k = NOMINAL if calibration == 'nominal' else SESSION[root.name.split('_')[2]]
    indices = np.linspace(0, len(pairs)-1, reference_count + 2, dtype=int)[1:-1]
    scene = root.name.removeprefix('rgbd_dataset_')
    rows, audit = [], []
    for i in tqdm(indices, desc=f'{scene}: reference poses'):
        chosen = select_views(pairs, i, separation=separation)
        if len(chosen) < 6:
            continue
        points, edge = anchor_queries(depth(pairs[i]), pairs[i], k)
        if not len(edge):
            continue
        residual, clean = ray_measurements(points, [pairs[j] for j in chosen], k)
        residual = residual.reshape(6, len(OFFSETS_MM), len(edge))
        clean = clean.reshape(residual.shape)
        audit.append(dict(scene=scene, role=role, reference=int(i), queries=len(edge),
                          boundary=int(edge.sum()), reference_time=float(pairs[i][0]),
                          witness_ids=','.join(map(str, chosen[:4])),
                          check_ids=','.join(map(str, chosen[4:]))))
        rows.extend(probe_rows(residual, clean, edge, scene, role, int(i), calibration))
    if not audit:
        raise ValueError(f'{scene}: no anchors with six separated views')
    return rows, audit


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene', nargs=2, action='append', metavar=('ROLE', 'TUM_ROOT'), required=True)
    p.add_argument('--refs', type=int, default=48)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--calibration', choices=('nominal', 'session'), default='nominal')
    p.add_argument('--separation', type=float, default=.035)
    args = p.parse_args()
    rows, audit = [], []
    for role, root in args.scene:
        scene_rows, scene_audit = run(Path(root), role, args.refs, args.calibration, args.separation)
        rows.extend(scene_rows)
        audit.extend(scene_audit)
        print(f'{Path(root).name}: {len(scene_audit)}/{args.refs} retained anchors', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / 'probe_counts.csv', rows)
    write_csv(args.out / 'anchor_audit.csv', audit)


if __name__ == '__main__':
    asyncio.run(main())
