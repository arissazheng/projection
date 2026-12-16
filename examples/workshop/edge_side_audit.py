"""Partition reference depth edges and trace the frozen 15 mm witness decisions."""
import argparse
import asyncio
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from budget_selection_ablation import VARS
from depth_observability import OFFSETS_MM, TOL, anchor_queries
from patch_observability import graspnet_frames, tum_frames
from room_explorer.support_ray_pilot import depth, observe

BANDS_MM = (10, 15, 20)
STATUSES = ('out_of_frame', 'missing_center', 'unclean_patch', 'occluded', 'hit', 'free')
OUTCOMES = ('hit_veto', 'too_few_admissible', 'free')
EXAMPLES = (('foreground', 'promoted'), ('background', 'promoted'), ('foreground', 'reversed'))


def reference_stencil(d):
    v, u = np.mgrid[12:d.shape[0]-12:8, 12:d.shape[1]-12:8]
    patch = np.stack([d[v+dv, u+du] for dv in (-2, 0, 2) for du in (-2, 0, 2)])
    valid = (patch.min(axis=0) >= .45) & (patch.max(axis=0) <= 3.)
    return u[valid], v[valid], patch[:, valid]


def edge_side(patch, band_mm):
    lo, center, hi = patch.min(axis=0), patch[4], patch.max(axis=0)
    near = center - lo <= band_mm / 1000
    far = hi - center <= band_mm / 1000
    return np.select([near & ~far, far & ~near], ['foreground', 'background'], default='ambiguous')


def trace_view(points, pose, d, k):
    # Reconstruct the projection and quality reasons; check against the frozen observer.
    r, clean = observe(points, pose, depth_image=d, intrinsics=k)
    fx, fy, cx, cy = k
    p = (points - pose[2]) @ pose[3]
    z = p[:, 2]
    u = np.rint(fx * p[:, 0] / np.maximum(z, 1e-6) + cx).astype(int)
    v = np.rint(fy * p[:, 1] / np.maximum(z, 1e-6) + cy).astype(int)
    inside = (u > 0) & (u < d.shape[1] - 1) & (v > 0) & (v < d.shape[0] - 1) & (z > 0)
    uc, vc = np.clip(u, 1, d.shape[1] - 2), np.clip(v, 1, d.shape[0] - 2)
    patch = np.stack([d[vc+dv, uc+du] for dv in (-1, 0, 1) for du in (-1, 0, 1)])
    measured = inside & (patch[4] > 0)
    spread = np.ptp(patch, axis=0)
    np.testing.assert_array_equal(measured, np.isfinite(r))
    np.testing.assert_array_equal(clean, measured & (patch.min(axis=0) > 0) & (spread < .035))
    state = np.select([~inside, ~measured, ~clean, r < -TOL, np.abs(r) <= TOL],
                      list(range(5)), default=5)
    return dict(r=r, clean=clean, state=state, u=u, v=v, z=z,
                center=np.where(inside, patch[4], np.nan), spread=np.where(inside, spread, np.nan))


def decisions(states):
    free = states == STATUSES.index('free')
    hit = states == STATUSES.index('hit')
    votes = free.sum(axis=0)
    two = free[:2].all(axis=0)
    four = (votes >= 2) & ~hit.any(axis=0)
    promoted, reversed_call = four & ~two, two & ~four
    np.testing.assert_array_equal(reversed_call, two & hit[2:].any(axis=0))
    assert not (promoted & ~free[2:].any(axis=0)).any()
    assert not (promoted & reversed_call).any()
    return dict(two_free=two, four_free=four, promoted=promoted, reversed=reversed_call,
                three_of_four=(votes >= 3) & ~hit.any(axis=0), all_four=(votes == 4) & ~hit.any(axis=0))


def count_group(states, changes):
    n = states.shape[1]
    counts = Counter(queries=n, **{name: int(mask.sum()) for name, mask in changes.items()})
    for budget in (2, 4):
        chunk = states[:budget]
        hit = (chunk == 4).any(axis=0)
        admissible = (chunk >= 4).sum(axis=0)
        clean = (chunk >= 3).sum(axis=0)
        # Without a hit, admissible returns are exactly the free votes at this cutoff.
        fate = np.select([hit, admissible < 2], [0, 1], default=2)
        counts.update({f'w{budget}_{reason}': int((fate == i).sum()) for i, reason in enumerate(OUTCOMES)})
        counts.update({f'w{budget}_clean_{i}': int((clean == i).sum()) for i in range(budget + 1)})
        lacking_clean = (fate == 1) & (clean < 2)
        lacking_votes = (fate == 1) & (clean >= 2)
        assert int(lacking_clean.sum() + lacking_votes.sum()) == counts[f'w{budget}_too_few_admissible']
        counts[f'w{budget}_no_hit_fewer_clean'] = int(lacking_clean.sum())
        counts[f'w{budget}_no_hit_fewer_votes'] = int(lacking_votes.sum())
    for prefix, chunk in [('pair', states[:2]), ('added', states[2:])]:
        for i, name in enumerate(STATUSES):
            counts[f'{prefix}_views_{name}'] = int((chunk == i).sum())
    for name in ('promoted', 'reversed'):
        selected = states[:, changes[name]]
        for prefix, chunk in [('pair', selected[:2]), ('added', selected[2:])]:
            for i, state in enumerate(STATUSES):
                counts[f'{name}_{prefix}_views_{state}'] = int((chunk == i).sum())
    return counts


def add_examples(examples, scene, anchor, ids, u, v, stencil, side, traces, changes):
    for stratum, change in EXAMPLES:
        key = (stratum, change)
        matches = np.flatnonzero((side == stratum) & changes[change])
        if key in examples or not len(matches):
            continue
        i = matches[0]
        examples[key] = [dict(example=f'{stratum}_{change}', condition=scene, anchor=anchor,
                              anchor_u=u[i], anchor_v=v[i],
                              reference_center_mm=stencil[4, i] * 1000,
                              reference_min_mm=stencil[:, i].min() * 1000,
                              reference_max_mm=stencil[:, i].max() * 1000,
                              witness_order=j, witness_id=ids[j],
                              slot='pair' if j <= 1 else 'added',
                              witness_u=t['u'][i], witness_v=t['v'][i],
                              projected_mm=t['z'][i] * 1000, measured_mm=t['center'][i] * 1000,
                              residual_mm=t['r'][i] * 1000, stencil_spread_mm=t['spread'][i] * 1000,
                              state=STATUSES[t['state'][i]]) for j, t in enumerate(traces)]


def run(scene, frames, examples):
    totals = defaultdict(Counter)
    for anchor, pose, d, k, witnesses, ids, sensor in frames:
        q, edge = anchor_queries(d, pose, k)
        if not len(edge):
            continue
        u, v, stencil = reference_stencil(d)
        np.testing.assert_array_equal(edge, np.ptp(stencil, axis=0) >= .035)
        traces = [trace_view(q, w, depth(w), k) if sensor is None else trace_view(q, *w[:3])
                  for w in witnesses[:4]]
        states = np.stack([t['state'] for t in traces]).reshape(4, len(OFFSETS_MM), len(edge))
        sides = {band: edge_side(stencil, band) for band in BANDS_MM}
        for j, offset in enumerate(OFFSETS_MM):
            if offset == 10:
                continue
            target = 'surface' if offset == 0 else 'offset_20_to_60mm'
            changes = decisions(states[:, j])
            for band, side in sides.items():
                for stratum in ('foreground', 'background', 'ambiguous', 'interior'):
                    keep = ~edge if stratum == 'interior' else edge & (side == stratum)
                    if keep.any():
                        totals[band, target, stratum].update(count_group(
                            states[:, j, keep], {name: mask[keep] for name, mask in changes.items()}))
            if offset == 0:
                boundary_side = np.where(edge, sides[15], 'interior')
                add_examples(examples, scene, anchor, ids, u, v, stencil, boundary_side, traces, changes)
    return [dict(condition=scene, band_mm=band, target=target, stratum=stratum, **counts)
            for (band, target, stratum), counts in totals.items()]


def check_frozen(df, path):
    archived = pd.read_csv(path).query("pair == '0,1'").rename(columns={'scene': 'condition'})
    keys = ['condition', 'region', 'target']
    assert set(df.condition) <= set(archived.condition)
    archived = archived[archived.condition.isin(df.condition)].set_index(keys).sort_index()
    region = np.where(df.stratum == 'interior', 'interior', 'boundary')
    for band in BANDS_MM:
        summed = df.assign(region=region).query('band_mm == @band').groupby(keys)[list(VARS)].sum()
        pd.testing.assert_frame_equal(summed.sort_index(), archived[list(VARS)])
    np.testing.assert_array_equal(df.four_free - df.two_free, df.promoted - df.reversed)
    for budget in (2, 4):
        cols = [f'w{budget}_{name}' for name in OUTCOMES]
        np.testing.assert_array_equal(df[cols].sum(axis=1), df.queries)
        np.testing.assert_array_equal(df[f'w{budget}_free'], df[{2: 'two_free', 4: 'four_free'}[budget]])
        np.testing.assert_array_equal(df[[f'w{budget}_clean_{j}' for j in range(budget + 1)]].sum(axis=1), df.queries)
    for prefix in ('pair', 'added'):
        np.testing.assert_array_equal(df[[f'{prefix}_views_{s}' for s in STATUSES]].sum(axis=1), 2 * df.queries)
        for col in ('promoted', 'reversed'):
            np.testing.assert_array_equal(df[[f'{col}_{prefix}_views_{s}' for s in STATUSES]].sum(axis=1), 2 * df[col])


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tum', nargs='*', type=Path, default=[])
    p.add_argument('--graspnet', type=Path)
    p.add_argument('--frozen', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--capture', action='store_true')
    args = p.parse_args()
    streams = [(r.name.removeprefix('rgbd_dataset_'), tum_frames(r, 64)) for r in args.tum]
    if args.graspnet:
        streams += [(f'graspnet_{s}_{cam}', graspnet_frames(args.graspnet / f'scene_{s}', cam))
                    for s in ('0017', '0114') for cam in ('kinect', 'realsense')]
    if not streams:
        p.error('provide --tum and/or --graspnet')
    examples = {}
    rows = [row for scene, frames in tqdm(streams, desc='Conditions') for row in run(scene, frames, examples)]
    df = pd.DataFrame(rows).sort_values(['condition', 'band_mm', 'target', 'stratum'])
    check_frozen(df, args.frozen)
    print(f'Archived counts match across {df.condition.nunique()} conditions, both regions and both targets.')
    bases = ('promoted', 'reversed', 'two_free', 'four_free')
    for name in bases:
        df[f'{name}_rate'] = df[name] / df.queries
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / 'edge_side_audit_counts.csv', index=False)
    if examples:
        pd.DataFrame([r for e in EXAMPLES if e in examples for r in examples[e]]).to_csv(
            args.out / 'edge_side_audit_examples.csv', index=False, float_format='%.9f')
    if args.capture:
        await capture(df)


async def capture(df):
    import qualia
    selected = df.query("target == 'surface' and stratum != 'interior'")
    records = [dict(study='edge_side', condition=row.condition, stratum=row.stratum,
                    comparison=f'frozen_pair_01_vs_four_band_{row.band_mm}mm', probes=int(row.queries),
                    promoted_rate=row.promoted / row.queries, cancelled_rate=row.reversed / row.queries,
                    two_rate=row.two_free / row.queries, four_rate=row.four_free / row.queries)
               for row in selected.itertuples(index=False)]
    ids = [':'.join(str(row[name]) for name in ('study', 'condition', 'stratum', 'comparison')) for row in records]
    receipt = await qualia.table('workshop-boundary-sensitivity').write(records, row_ids=ids)
    print(receipt['claim_id'], receipt['row_count'])


if __name__ == '__main__':
    asyncio.run(main())
