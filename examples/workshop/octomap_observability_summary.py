"""Validate paired denominators and freeze occupancy cutoffs on Freiburg 1 desk."""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import numpy as np
import pandas as pd


DEV = 'freiburg1_desk'
BUDGET = .005
KEYS = ['scene', 'reference', 'region', 'method', 'views', 'cutoff', 'offset_mm']
GROUP = ['dataset', 'scene', 'reference', 'region', 'method', 'views', 'cutoff']
ENDPOINT = ['queries', 'free', 'scoreable']


def rates(data):
    anchor = data[data.offset_mm.eq(0)][GROUP + ENDPOINT].rename(columns={s: 'surface_' + s for s in ENDPOINT})
    ranges = (data[data.offset_mm.isin([20, 30, 40, 60])].groupby(GROUP, as_index=False)[ENDPOINT].sum()
              .rename(columns={s: 'offset_' + s for s in ENDPOINT}))
    both = anchor.merge(ranges, on=GROUP, validate='one_to_one')
    both['false_free'] = both.surface_free / both.surface_queries
    both['detect'] = both.offset_free / both.offset_queries
    both['surface_coverage'] = both.surface_scoreable / both.surface_queries
    both['offset_coverage'] = both.offset_scoreable / both.offset_queries
    return both


def validated(data, root):
    assert not data.duplicated(KEYS).any()
    assert (data.free.le(data.scoreable) & data.scoreable.le(data.queries)).all()
    assert data.groupby(['scene', 'reference', 'region', 'offset_mm']).queries.nunique().eq(1).all()
    occ = data[data.method.eq('octomap')].sort_values('cutoff')
    groups = occ.groupby(['scene', 'reference', 'region', 'views', 'offset_mm'])
    assert groups.scoreable.nunique().eq(1).all()
    assert groups.free.diff().fillna(0).ge(0).all()
    for scene in data.scene.unique():
        with np.load(root / f'{scene}_occupancy.npz') as payload:
            prob = payload['p_occupied']
            assert prob.shape == (2, 6, payload['anchor_queries'].sum())
            assert not (np.isfinite(prob[0]) & np.isnan(prob[1])).any()
            assert ((prob[np.isfinite(prob)] >= 0) & (prob[np.isfinite(prob)] <= 1)).all()
            total = occ[(occ.scene.eq(scene)) & occ.reference.eq('anchor') & occ.cutoff.eq(.5)]
            for i, views in enumerate(payload['views']):
                grouped = total[total.views.eq(views)].groupby('offset_mm')
                np.testing.assert_array_equal(grouped.scoreable.sum().to_numpy(), np.isfinite(prob[i]).sum(axis=1))
                np.testing.assert_array_equal(grouped.free.sum().to_numpy(), (prob[i] < .5).sum(axis=1))


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--check-capture', action='store_true')
    parser.add_argument('--table-name', default='workshop-published-occupancy-v1')
    parser.add_argument('--match-direct', action='store_true', help='Calibrate ray policies to the same development risk budget')
    parser.add_argument('--matched-anchor-run', type=Path, help='Require another stride run to have the same anchor and ray data')
    args = parser.parse_args()
    data = pd.read_csv(args.root / 'occupancy_counts.csv')
    if args.matched_anchor_run:
        roots = (args.root, args.matched_anchor_run)
        pd.testing.assert_frame_equal(*(pd.read_csv(root / 'occupancy_anchor_audit.csv').drop(columns=['stride_px', 'scan_counts']) for root in roots))
        other = pd.read_csv(args.matched_anchor_run / 'occupancy_counts.csv')
        pd.testing.assert_frame_equal(*(d[d.method.ne('octomap')].sort_values(KEYS).reset_index(drop=True) for d in (data, other)))
    if args.check_capture:
        import qualia

        snapshot = await qualia.table(args.table_name).read()
        captured = pd.DataFrame(snapshot['rows'])[list(data.columns)]
        pd.testing.assert_frame_equal(data.sort_values(KEYS).reset_index(drop=True),
                                      captured.sort_values(KEYS).reset_index(drop=True), check_dtype=False)
    validated(data, args.root)
    curves = rates(data)
    curves.to_csv(args.root / 'occupancy_rates.csv', index=False)
    dev = curves[curves.scene.eq(DEV) & curves.reference.eq('anchor')].copy()
    if not args.match_direct:
        dev = dev[dev.method.eq('octomap')].copy()
    dev['conservative_tie'] = np.where(dev.method.eq('octomap'), dev.cutoff, -dev.cutoff)
    strata = ['method', 'region', 'views']
    picked = (dev[dev.false_free.le(BUDGET)].sort_values(['detect', 'false_free', 'conservative_tie'], ascending=[False, True, True])
              .drop_duplicates(strata))
    columns = strata + ['cutoff', 'false_free', 'detect']
    assert len(picked) == len(dev[strata].drop_duplicates())
    picked[columns].to_csv(args.root / 'occupancy_development_cutoffs.csv', index=False)
    print('Frozen development cutoffs:'); print(picked[columns].to_string(index=False))
    default = curves[(curves.method.ne('octomap') & curves.cutoff.eq(.015)) | (curves.method.eq('octomap') & curves.cutoff.eq(.5))].assign(
        policy=lambda d: np.where(d.method.eq('octomap'), 'octomap_default', d.method))
    calibration_key = strata + ['cutoff']
    calibrated = curves.merge(picked[calibration_key], on=calibration_key, validate='many_to_one')
    policies = pd.concat([default, calibrated.assign(policy=lambda d: d.method + '_dev_budget')], ignore_index=True)
    cohort = data[data.method.eq('octomap') & data.views.eq(4) & data.cutoff.eq(.5)]
    attrition = cohort.pivot(index=['dataset', 'scene', 'region', 'offset_mm'], columns='reference', values='queries').reset_index()
    attrition['retained_fraction'] = attrition.crosschecked.fillna(0) / attrition.anchor
    attrition.to_csv(args.root / 'occupancy_crosscheck_attrition.csv', index=False)
    policies.to_csv(args.root / 'occupancy_transfer_by_scene.csv', index=False)
    confirm = policies[policies.scene.ne(DEV)]
    columns = [k for k in policies.columns if k.startswith(('surface_', 'offset_')) and not k.endswith('_coverage')]
    pooled = confirm.groupby(['reference', 'region', 'views', 'policy'], as_index=False)[columns].sum()
    pooled['false_free'] = pooled.surface_free / pooled.surface_queries
    pooled['detect'] = pooled.offset_free / pooled.offset_queries
    pooled['surface_coverage'] = pooled.surface_scoreable / pooled.surface_queries
    pooled['offset_coverage'] = pooled.offset_scoreable / pooled.offset_queries
    pooled.to_csv(args.root / 'occupancy_transfer_pooled.csv', index=False)
    print(pooled[pooled.reference.eq('anchor')].to_string(index=False, float_format=lambda x: f'{x:.4f}'))


if __name__ == '__main__':
    asyncio.run(main())
