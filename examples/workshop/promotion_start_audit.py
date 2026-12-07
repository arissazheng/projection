"""Partition frozen 15 mm RGB-D promotions by first-pair vote state."""

import argparse
import asyncio
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from budget_selection_ablation import VARS
from cross_sensor_observability import read_residual
from depth_observability import OFFSETS_MM, TOL, anchor_queries, ray_measurements
from edge_side_audit import edge_side, reference_stencil
from patch_observability import graspnet_frames, tum_frames

STARTS = ('zero', 'one')
GROUPS = ('boundary', 'interior', 'foreground', 'background', 'ambiguous', 'extrema_near')


def count_states(residual, clean, mask):
    clean = clean[:, mask]
    r = residual[:, mask]
    free = clean & (r > TOL)
    hit = clean & (np.abs(r) <= TOL)
    pair_clean = clean[:2].sum(axis=0)
    pair_votes = free[:2].sum(axis=0)
    pair_hit = hit[:2].any(axis=0)
    added_votes = free[2:].sum(axis=0)
    added_hit = hit[2:].any(axis=0)
    two = pair_votes == 2
    four = (free.sum(axis=0) >= 2) & ~hit.any(axis=0)
    promotions = four & ~two
    stats = Counter(queries=len(pair_votes), two_free=int(two.sum()), four_free=int(four.sum()),
                    promoted=int(promotions.sum()), reversed=int((two & ~four).sum()),
                    three_of_four=int(((free.sum(axis=0) >= 3) & ~hit.any(axis=0)).sum()),
                    all_four=int((free.all(axis=0) & ~hit.any(axis=0)).sum()),
                    pair_hit=int(pair_hit.sum()))
    for c in range(3):
        stats[f'clean_{c}'] = int((pair_clean == c).sum())
    for needed, name in ((2, 'zero'), (1, 'one')):
        start = ~pair_hit & (pair_votes == 2 - needed)
        promoted = start & ~added_hit & (added_votes >= needed)
        np.testing.assert_array_equal(promoted, start & promotions)
        stats[f'no_hit_{name}'] = int(start.sum())
        stats[f'promoted_{name}'] = int(promoted.sum())
        for c in range(3):
            stats[f'no_hit_{name}_clean_{c}'] = int((start & (pair_clean == c)).sum())
            stats[f'promoted_{name}_clean_{c}'] = int((promoted & (pair_clean == c)).sum())
    return stats


def run(capture, frames):
    totals = defaultdict(Counter)
    for _, pose, d, k, witnesses, _, sensor in frames:
        q, boundary = anchor_queries(d, pose, k)
        if not len(boundary):
            continue
        _, _, stencil = reference_stencil(d)
        np.testing.assert_array_equal(boundary, np.ptp(stencil, axis=0) >= .035)
        side = edge_side(stencil, 15)
        groups = {'boundary': boundary, 'interior': ~boundary}
        groups.update({name: boundary & (side == name) for name in GROUPS[2:5]})
        groups['extrema_near'] = groups['foreground'] | groups['background']
        if sensor is None:
            r, c = ray_measurements(q, witnesses[:4], k)
        else:
            r, c = map(np.stack, zip(*(read_residual(q, w) for w in witnesses[:4])))
        r, c = (x.reshape(4, len(OFFSETS_MM), len(boundary)) for x in (r, c))
        for j, offset in enumerate(OFFSETS_MM):
            if offset == 10:
                continue
            target = 'surface' if offset == 0 else 'offset_20_to_60mm'
            for stratum, mask in groups.items():
                if target == 'surface' or stratum in ('boundary', 'interior'):
                    totals[target, stratum].update(count_states(r[:, j], c[:, j], mask))
    return [dict(capture=capture, target=target, stratum=stratum, **totals[target, stratum])
            for target, stratum in totals]


def check_counts(df, frozen, edge_archive):
    archived = pd.read_csv(frozen).query("pair == '0,1'").rename(columns={'scene': 'capture', 'region': 'stratum'})
    keys = ['capture', 'target', 'stratum']
    eligible = df.query("stratum in ['boundary', 'interior']")
    expected = archived[archived.capture.isin(df.capture)]
    pd.testing.assert_frame_equal(eligible.set_index(keys)[list(VARS)].sort_index(),
                                  expected.set_index(keys)[list(VARS)].sort_index())
    edge = df.query("target == 'surface' and stratum in ['foreground', 'background', 'ambiguous', 'interior']")
    previous = pd.read_csv(edge_archive).query("target == 'surface' and band_mm == 15").rename(columns={'condition': 'capture'})
    previous = previous[previous.capture.isin(df.capture)]
    check = edge.set_index(keys).sort_index()
    prior = previous.set_index(keys).sort_index()
    # The archived side audit omitted empty bins; only zero-count bins may be absent.
    omitted = check.index.difference(prior.index)
    assert (check.loc[omitted] == 0).all().all()
    check = check.drop(index=omitted)
    pd.testing.assert_frame_equal(check[list(VARS)], prior[list(VARS)])
    for c in range(3):
        np.testing.assert_array_equal(check[f'clean_{c}'], prior[f'w2_clean_{c}'])
    np.testing.assert_array_equal(df.queries, df[['pair_hit', 'no_hit_zero', 'no_hit_one', 'two_free']].sum(axis=1))
    np.testing.assert_array_equal(df.queries, df[[f'clean_{c}' for c in range(3)]].sum(axis=1))
    np.testing.assert_array_equal(df.promoted, df.promoted_zero + df.promoted_one)
    np.testing.assert_array_equal(df.four_free - df.two_free, df.promoted - df.reversed)
    count_cols = df.columns.difference(keys)
    surfaces = df.query("target == 'surface'").set_index(['capture', 'stratum'])
    for lhs, first, second in [('boundary', 'ambiguous', 'extrema_near'),
                               ('extrema_near', 'foreground', 'background')]:
        a, b, c = (surfaces.xs(group, level='stratum')[count_cols] for group in (lhs, first, second))
        pd.testing.assert_frame_equal(a, b + c)


def add_pool(df):
    surfaces = df.query("target == 'surface'")
    pools = []
    for label, mask in [('pooled_all_conditions', np.ones(len(surfaces), bool)),
                        ('pooled_tum', surfaces.capture.str.startswith('freiburg')),
                        ('pooled_graspnet', surfaces.capture.str.startswith('graspnet'))]:
        if mask.any():
            pooled = surfaces.loc[mask].groupby(['target', 'stratum']).sum(numeric_only=True).reset_index()
            pools.append(pooled.assign(capture=label))
    return pd.concat([df, *pools], ignore_index=True)


def products(df):
    rows = []
    for capture, subset in df.query("target == 'surface'").groupby('capture'):
        by_stratum = subset.set_index('stratum')
        for a, b in [('boundary', 'interior'), ('ambiguous', 'extrema_near')]:
            left, right = (by_stratum.loc[s] for s in (a, b))
            for start in STARTS:
                n_a, n_b = (int(x[f'no_hit_{start}']) for x in (left, right))
                if n_a == 0 or n_b == 0:
                    continue
                s_a, s_b = n_a / left.queries, n_b / right.queries
                q_a, q_b = (x[f'promoted_{start}'] / n for x, n in ((left, n_a), (right, n_b)))
                composition = 100 * (s_a - s_b) * (q_a + q_b) / 2
                conditional = 100 * (q_a - q_b) * (s_a + s_b) / 2
                difference = 100 * (s_a * q_a - s_b * q_b)
                np.testing.assert_allclose(composition + conditional, difference, atol=1e-12)
                rows.append(dict(capture=capture, stratum=f'{a}_minus_{b}', start=start,
                                 n_left=int(left.queries), n_right=int(right.queries),
                                 composition_pp=composition, conditional_pp=conditional, difference_pp=difference))
    return pd.DataFrame(rows)


async def capture_table(df):
    import qualia

    records = []
    for row in df.query("target == 'surface'").to_dict('records'):
        metrics = [(f'pair_clean_{c}_share', row['queries'], row[f'clean_{c}']) for c in range(3)]
        metrics.extend((name, row['queries'], row[name]) for name in ('pair_hit', 'two_free', 'promoted', 'reversed'))
        for start in STARTS:
            n, p = row[f'no_hit_{start}'], row[f'promoted_{start}']
            metrics.extend([(f'no_hit_{start}_share', row['queries'], n),
                            (f'promoted_{start}_contribution', row['queries'], p),
                            (f'promoted_given_{start}', n, p)])
        records.extend(dict(study='promotion_start', capture=row['capture'], stratum=row['stratum'],
                            contrast=name, n=int(n), delta_pp=float(100 * p / n))
                       for name, n, p in metrics if n)
    ids = [':'.join(row[k] for k in ('study', 'capture', 'stratum', 'contrast')) for row in records]
    receipt = await qualia.table('workshop-strong-review').write(records, row_ids=ids)
    print(f"Runtime evidence: {receipt['claim_id']}; wrote {len(records)} rows")


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tum', nargs='*', type=Path, default=[])
    p.add_argument('--graspnet', type=Path)
    p.add_argument('--frozen', type=Path, required=True)
    p.add_argument('--edge-archive', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--capture', action='store_true')
    args = p.parse_args()
    streams = [(t.name.removeprefix('rgbd_dataset_'), tum_frames(t, 64)) for t in args.tum]
    if args.graspnet:
        streams.extend((f'graspnet_{s}_{cam}', graspnet_frames(args.graspnet / f'scene_{s}', cam))
                       for s in ('0017', '0114') for cam in ('kinect', 'realsense'))
    if not streams:
        p.error('provide --tum and/or --graspnet')
    df = pd.DataFrame([row for name, frames in tqdm(streams, desc='Conditions') for row in run(name, frames)])
    check_counts(df, args.frozen, args.edge_archive)
    print(f'Frozen count checks passed for {df.capture.nunique()} conditions and both targets.')
    full = add_pool(df).sort_values(['capture', 'target', 'stratum'])
    args.out.mkdir(parents=True, exist_ok=True)
    full.to_csv(args.out / 'promotion_start_counts.csv', index=False)
    products(full).to_csv(args.out / 'promotion_start_decomposition.csv', index=False, float_format='%.12g')
    if args.capture:
        await capture_table(full)


if __name__ == '__main__':
    asyncio.run(main())
