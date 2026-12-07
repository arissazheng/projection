"""Freeze paired laser surface / conservative free proxies and score two sensor views."""
import argparse
import asyncio
import os

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from reference_bonn_validate import CX, CY, DEPTH_SCALE, DISTORTION, FX, FY, laser_strata

REGIONS = ('interior', 'boundary_near', 'boundary_far')
OFFSET_M = .120  # optical-axis displacement in laser-world metres
CUTOFF_M = .060
FUSION_TRUNC_M = .100


def distort(x, y):
    k1, k2, p1, p2, k3 = DISTORTION
    r2 = x*x + y*y
    radial = 1 + r2*(k1 + r2*(k2 + r2*k3))
    return (x*radial + 2*p1*x*y + p2*(r2 + 2*x*x),
            y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y)


def pixel_rays(u, v):
    """Return undistorted camera rays with optical Z=1 for distorted PNG pixels."""
    xd, yd = (np.asarray(u) - CX) / FX, (np.asarray(v) - CY) / FY
    x, y = xd.copy(), yd.copy()
    for _ in range(8):
        pred_x, pred_y = distort(x, y)
        x, y = x + xd - pred_x, y + yd - pred_y
    x_check, y_check = distort(x, y)
    if not (np.allclose(x_check, xd, atol=1e-7) and np.allclose(y_check, yd, atol=1e-7)):
        raise ValueError('Pixel distortion inversion did not converge')
    return np.stack((x, y, np.ones_like(x)), axis=-1)


def get_views(root):
    views = {}
    for name in sorted(os.listdir(root)):
        if name.startswith('laser_depth_') and name.endswith('.npz'):
            time = name.removeprefix('laser_depth_').removesuffix('.npz')
            with np.load(os.path.join(root, name)) as f:
                laser = f['depth_m']
                pose = f['camera_to_laser']
            views[time] = (laser, pose)
    return views


def observe(xyz, depth, pose, roughness):
    inv = np.linalg.inv(pose)
    camera = xyz @ inv[:3, :3].T + inv[:3, 3]
    x, y, z = camera.T
    nx, ny = x / np.maximum(z, 1e-8), y / np.maximum(z, 1e-8)
    domain = (np.abs(nx) <= .8) & (np.abs(ny) <= .65)
    pu, pv = distort(np.where(domain, nx, 0), np.where(domain, ny, 0))
    u, v = np.rint(FX*pu+CX).astype(int), np.rint(FY*pv+CY).astype(int)
    inside = (z > 0) & domain & (u >= 1) & (v >= 1) & (u < depth.shape[1]-1) & (v < depth.shape[0]-1)
    u, v = np.clip(u, 1, depth.shape[1]-2), np.clip(v, 1, depth.shape[0]-2)
    patch = np.stack([depth[v+dy, u+dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    scale = np.cbrt(np.linalg.det(pose[:3, :3]))
    positive = np.isfinite(patch) & (patch > 0)
    valid = inside & positive[4]
    filled = np.where(positive, patch, 0.)
    clean = valid & positive.all(axis=0) & (scale*np.ptp(filled, axis=0) <= roughness)
    centered = np.where(valid, patch[4], z)
    minimum = np.where(clean, filled.min(axis=0), z)
    return np.where(valid, scale*(centered - z), np.nan), clean, scale*(minimum - z)


def witness_ids(anchor, views):
    pose = views[anchor][1]
    origin = pose[:3, 3]
    axis = pose[:3, 2] / np.linalg.norm(pose[:3, 2])
    candidates = []
    for time, (_, candidate) in views.items():
        baseline = np.linalg.norm(candidate[:3, 3] - origin)
        forward = candidate[:3, 2] / np.linalg.norm(candidate[:3, 2])
        if .075 <= baseline <= 1.20 and axis @ forward >= .70:
            candidates.append((abs(float(time)-float(anchor)), time))
    chosen = []
    for _, time in sorted(candidates):
        if all(np.linalg.norm(views[time][1][:3, 3]-views[j][1][:3, 3]) >= .075 for j in chosen):
            chosen.append(time)
        if len(chosen) == 2:
            break
    return chosen


def freeze(views):
    records, audit = [], []
    for anchor, (laser, pose) in tqdm(views.items(), desc='Freezing Leica query pairs'):
        witnesses = witness_ids(anchor, views)
        eligible_strata = laser_strata(laser)
        sampling = np.zeros_like(laser, dtype=bool)
        sampling[12:-12:6, 12:-12:6] = True
        zvalid = (.6 <= laser) & (laser <= 3.0)
        scale = np.cbrt(np.linalg.det(pose[:3, :3]))
        for region in REGIONS:
            v, u = np.nonzero(sampling & eligible_strata[region] & zvalid)
            start = len(u)
            surface_ok = free_ok = keep = np.zeros(start, dtype=bool)
            if len(witnesses) == 2 and start:
                z = laser[v, u]
                dirs = pixel_rays(u, v)
                surface = (z[:, None] * dirs) @ pose[:3, :3].T + pose[:3, 3]
                free = ((z - OFFSET_M/scale)[:, None] * dirs) @ pose[:3, :3].T + pose[:3, 3]
                surface_ok = np.ones(start, dtype=bool)
                free_ok = np.ones(start, dtype=bool)
                for witness in witnesses:
                    d, wpose = views[witness]
                    surface_residual, surface_smooth, _ = observe(surface, d, wpose, .050)
                    _, free_smooth, free_lower = observe(free, d, wpose, .050)
                    surface_ok &= surface_smooth & (np.abs(surface_residual) <= .020)
                    free_ok &= free_smooth & (free_lower >= .080)
                keep = surface_ok & free_ok
                for label, offset, points in [('surface', 0, surface), ('free', 120, free)]:
                    records.extend((anchor, *witnesses, region, int(i), int(j), label, offset, *point)
                                   for i, j, point in zip(u[keep], v[keep], points[keep]))
            audit.append(dict(anchor=anchor, region=region, witness1=witnesses[0] if witnesses else '',
                              witness2=witnesses[1] if len(witnesses) == 2 else '', candidates=start,
                              two_witness_candidates=start if len(witnesses) == 2 else 0,
                              laser_surface_verified=int(surface_ok.sum()),
                              laser_free_verified=int(free_ok.sum()), laser_paired=int(keep.sum())))
    names = ('anchor', 'witness1', 'witness2', 'region', 'u', 'v', 'label', 'offset_mm', 'x', 'y', 'z')
    return pd.DataFrame(records, columns=names), audit


def compare(queries, views, root):
    depths = {}
    depth_dir = os.path.join(root, 'rgbd_bonn_static_close_far', 'depth')
    rows, residual_rows = [], []
    for (anchor, w1, w2), group in queries.groupby(['anchor', 'witness1', 'witness2']):
        xyz = group[['x', 'y', 'z']].to_numpy()
        residuals, clean = [], []
        for w in (w1, w2):
            if w not in depths:
                d = np.asarray(Image.open(os.path.join(depth_dir, f'{w}.png'))) / DEPTH_SCALE
                depths[w] = np.where((.45 <= d) & (d <= 3.), d, 0.)
            residual, valid, _ = observe(xyz, depths[w], views[w][1], .035)
            residuals.append(residual)
            clean.append(valid)
        residual = np.array(residuals)
        clean = np.array(clean)
        eligible = clean & (residual >= -CUTOFF_M)
        count = eligible.sum(0)
        mean = np.divide(np.where(eligible, np.clip(residual, -CUTOFF_M, FUSION_TRUNC_M), 0).sum(0),
                         count, out=np.full(len(group), np.nan), where=count > 0)
        any_hit = (clean & (np.abs(residual) <= CUTOFF_M)).any(0)
        second = np.where((count == 2) & ~any_hit, np.min(residual, axis=0), np.nan)
        scores = {'mean_projective': mean, 'two_clean_no_hit': second}
        for region in REGIONS:
            for label in ('surface', 'free'):
                select = (group.region == region).to_numpy() & (group.label == label).to_numpy()
                if not np.any(select):
                    continue
                for name, score in scores.items():
                    rows.append(dict(anchor=anchor, region=region, label=label, method=name,
                                     queries=int(select.sum()), scoreable=int(np.isfinite(score[select]).sum()),
                                     free=int((score[select] > CUTOFF_M).sum())))
                if label == 'surface':
                    for wi, witness in enumerate((w1, w2)):
                        area = residual[wi, select]
                        numeric = area[np.isfinite(area)]
                        residual_rows.append(dict(anchor=anchor, witness=witness, region=region,
                                                  queries=int(select.sum()), measured=len(numeric),
                                                  clean=int(clean[wi, select].sum()),
                                                  p50_abs_mm=float(1000*np.median(np.abs(numeric))) if len(numeric) else None,
                                                  p90_abs_mm=float(1000*np.quantile(np.abs(numeric), .9)) if len(numeric) else None))
    return rows, residual_rows


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='data/public_workshop/bonn_reference')
    parser.add_argument('--freeze-only', action='store_true')
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    views = get_views(args.root)
    queries, audit = freeze(views)
    audit_frame = pd.DataFrame(audit)
    audit_frame.to_csv(os.path.join(args.root, 'coarse_attrition.csv'), index=False)
    print(audit_frame.groupby('region')[['candidates', 'two_witness_candidates', 'laser_surface_verified', 'laser_free_verified', 'laser_paired']].sum())
    archive = {f'query_{field}': queries[field].to_numpy(dtype=str if field in {'anchor', 'witness1', 'witness2', 'region', 'label'} else int)
               for field in ('anchor', 'witness1', 'witness2', 'region', 'u', 'v', 'label', 'offset_mm')}
    np.savez_compressed(os.path.join(args.root, 'coarse_queries.npz'), **archive,
                        query_xyz_m=queries[['x', 'y', 'z']].to_numpy(dtype=float))
    if args.capture:
        import qualia

        print(await qualia.table('workshop-bonn-coarse-attrition', title='Bonn laser query eligibility by anchor and region').write(
            audit, row_ids=[f"{r['anchor']}:{r['region']}" for r in audit]))
    if args.freeze_only or queries.empty:
        return
    score, residual = compare(queries, views, args.root)
    for stem, rows in [('score', score), ('surface_residual', residual)]:
        frame = pd.DataFrame(rows)
        frame.to_csv(os.path.join(args.root, f'coarse_{stem}.csv'), index=False)
        print(frame.head().to_string(index=False))
        if args.capture:
            title = 'Bonn coarse two-view decisions' if stem == 'score' else 'Sensor disagreement on laser-verified surface queries'
            keys = ('anchor', 'region', 'label', 'method') if stem == 'score' else ('anchor', 'witness', 'region')
            print(await qualia.table(f'workshop-bonn-coarse-{stem.replace("_", "-")}', title=title).write(
                rows, row_ids=[':'.join(r[k] for k in keys) for r in rows]))


if __name__ == '__main__':
    asyncio.run(main())
