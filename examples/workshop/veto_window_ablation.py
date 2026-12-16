"""Is the 3 x 3, +/-15 mm neighborhood veto a tuned peak?

Free votes are unchanged from the frozen rule (clean 3 x 3 neighborhood, residual > 15 mm).
Only the veto varies: any valid witness pixel in a k x k window around the projected query
whose depth lies within +/-tol of the query depth cancels the free call. k = 1 is the
any-center-hit veto. Fixed quorum q = 2 on the first n = 2, 4 and 6 selected witnesses.

PYTHONPATH=. python examples/workshop/veto_window_ablation.py --tum $TUM/rgbd_dataset_freiburg1_desk \
  $TUM/rgbd_dataset_freiburg2_desk $TUM/rgbd_dataset_freiburg3_cabinet \
  $TUM/rgbd_dataset_freiburg3_long_office_household --out examples/workshop/veto_window
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_observability import OFFSETS_MM, TOL, anchor_queries  # noqa: E402
from edge_side_audit import edge_side, reference_stencil  # noqa: E402
from patch_observability import tum_frames  # noqa: E402
from room_explorer.support_ray_pilot import depth, observe  # noqa: E402

DEV = {'freiburg1_desk'}
CUTOFF = .015
W = 6
WINDOWS = (1, 3, 5, 7)
TOLS_MM = (10, 15, 25)
BUDGETS = (2, 4, 6)


def window_hits(points, pose, d, k, size, tols):
    """For each tolerance, whether any valid pixel in the size x size window lies within tol of query depth."""
    fx, fy, cx, cy = k
    p = (points - pose[2]) @ pose[3]
    z = p[:, 2]
    u = np.rint(fx * p[:, 0] / np.maximum(z, 1e-6) + cx).astype(int)
    v = np.rint(fy * p[:, 1] / np.maximum(z, 1e-6) + cy).astype(int)
    h, w = d.shape
    r = size // 2
    # Same image-border rule as the 3 x 3 lookup in veto_gate_ablation, so window 3 / 15 mm reproduces it.
    center = (u > 0) & (u < w - 1) & (v > 0) & (v < h - 1) & (z > 0)
    best = np.full(len(z), np.inf)
    for dv in range(-r, r + 1):
        for du in range(-r, r + 1):
            uu, vv = u + du, v + dv
            inside = center & (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
            val = np.where(inside, d[np.clip(vv, 0, h - 1), np.clip(uu, 0, w - 1)], 0.)
            gap = np.where(val > 0, np.abs(val - z), np.inf)
            best = np.minimum(best, gap)
    return {tol: best <= tol / 1000 for tol in tols}


def run(root, refs):
    scene = root.name.removeprefix('rgbd_dataset_')
    rows = []
    for anchor_id, anchor, d_ref, k, witnesses, _, _ in tum_frames(root, refs):
        points, edge = anchor_queries(d_ref, anchor, k)
        _, _, patch = reference_stencil(d_ref)
        side = np.where(edge, edge_side(patch, 15), 'interior')
        region = np.where(side == 'interior', 'interior', 'boundary')
        votes, hits = [], {}
        for w in witnesses[:W]:
            dw = depth(w)
            r, clean = observe(points, w, depth_image=dw, intrinsics=k)
            votes.append(clean & (r > CUTOFF))
            for size in WINDOWS:
                for tol, hit in window_hits(points, w, dw, k, size, TOLS_MM).items():
                    hits.setdefault((size, tol), []).append(hit)
        n_q = len(edge)
        vote = np.stack(votes).reshape(W, len(OFFSETS_MM), n_q)
        for oi, offset in enumerate(OFFSETS_MM):
            if offset == 10:
                continue
            target = 'surface' if offset == 0 else 'offset'
            for (size, tol), h in hits.items():
                hit = np.stack(h).reshape(W, len(OFFSETS_MM), n_q)[:, oi]
                for n in BUDGETS:
                    free = (vote[:n, oi].sum(axis=0) >= 2) & ~hit[:n].any(axis=0)
                    for reg in ('boundary', 'interior'):
                        m = region == reg
                        rows.append(dict(scene=scene, anchor=anchor_id, region=reg, target=target, window=size,
                                         tol_mm=tol, n=n, queries=int(m.sum()), free=int((free & m).sum())))
    return pd.DataFrame(rows)


def summarize(df):
    g = df.groupby(['scene', 'region', 'target', 'window', 'tol_mm', 'n'])[['queries', 'free']].sum()
    g['rate'] = 100 * g.free / g.queries
    g = g.reset_index()
    g['split'] = np.where(g.scene.isin(DEV), 'development', 'evaluation')
    r = g.groupby(['split', 'region', 'target', 'window', 'tol_mm', 'n']).rate.mean().unstack('target')
    r = r.rename(columns={'surface': 'disagreement', 'offset': 'detection'}).reset_index()
    base = r[r.n == 2].set_index(['split', 'region', 'window', 'tol_mm'])
    for n in (4, 6):
        cur = r[r.n == n].set_index(['split', 'region', 'window', 'tol_mm'])
        r.loc[r.n == n, 'disagreement_change_from_n2'] = (cur.disagreement - base.disagreement).to_numpy()
    return r


def bootstrap(df, draws=2000, seed=0):
    """Paired anchor bootstrap of the n = 2 -> 4 and 2 -> 6 boundary disagreement change, evaluation split."""
    rng = np.random.default_rng(seed)
    d = df[(df.target == 'surface') & (df.region == 'boundary') & ~df.scene.isin(DEV)]
    per = d.pivot_table(index=['scene', 'anchor'], columns=['window', 'tol_mm', 'n'], values=['queries', 'free'],
                        aggfunc='sum')
    rows = []
    for size in WINDOWS:
        for tol in TOLS_MM:
            for n in (4, 6):
                stats = []
                for b in range(draws + 1):
                    deltas = []
                    for scene, grp in per.groupby(level='scene'):
                        idx = np.arange(len(grp)) if b == 0 else rng.integers(0, len(grp), len(grp))
                        g = grp.iloc[idx]
                        q = g[('queries', size, tol, 2)].sum()
                        deltas.append(100 * (g[('free', size, tol, n)].sum() - g[('free', size, tol, 2)].sum()) / q)
                    stats.append(np.mean(deltas))
                lo, hi = np.percentile(stats[1:], [2.5, 97.5])
                rows.append(dict(window=size, tol_mm=tol, n=n, change=stats[0], low=lo, high=hi))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tum', nargs='+', type=Path, required=True)
    p.add_argument('--refs', type=int, default=64)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    counts = Path(f'{args.out}_anchor_counts.csv.gz')
    if counts.exists():
        df = pd.read_csv(counts)
    else:
        df = pd.concat([run(root, args.refs) for root in args.tum], ignore_index=True)
        df.to_csv(counts, index=False)
    summarize(df).round(3).to_csv(f'{args.out}_rates.csv', index=False)
    bootstrap(df).round(2).to_csv(f'{args.out}_contrasts.csv', index=False)


if __name__ == '__main__':
    main()
