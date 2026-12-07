"""Audit every nested two-of-four witness pair and the corresponding full set."""
import argparse
import asyncio
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from cross_sensor_observability import read_residual
from depth_observability import OFFSETS_MM, TOL, anchor_queries, ray_measurements, write_csv
from patch_observability import graspnet_frames, tum_frames

PAIRS = tuple(combinations(range(4), 2))
VARS = ('queries', 'two_free', 'four_free', 'promoted', 'reversed', 'three_of_four', 'all_four')


def audit_chunk(residual, clean):
    free = clean & (residual > TOL)
    hit = clean & (np.abs(residual) <= TOL)
    votes = free.sum(axis=0)
    no_hit = ~hit.any(axis=0)
    four = (votes >= 2) & no_hit
    out = []
    for pair in PAIRS:
        s = list(pair)
        others = list(set(range(4)) - set(pair))
        two = free[s].all(axis=0)
        promoted = four & ~two
        reversed_call = two & ~four
        # Adding views cannot subtract free votes. It can undo a two-vote
        # decision only by contributing a new surface hit.
        np.testing.assert_array_equal(reversed_call, two & hit[others].any(axis=0))
        assert not (promoted & ~free[others].any(axis=0)).any()
        out.append((pair, [two, four, promoted, reversed_call, (votes >= 3) & no_hit, (votes == 4) & no_hit]))
    return out


def run(scene, frames):
    totals = defaultdict(lambda: np.zeros(len(VARS), dtype=np.int64))
    n_anchors = 0
    for index, pose, d, k, witnesses, chosen, sensor in frames:
        q, edge = anchor_queries(d, pose, k)
        if not len(edge):
            continue
        n_anchors += 1
        if sensor is None:
            residual, clean = ray_measurements(q, witnesses[:4], k)
        else:
            residual, clean = map(np.stack, zip(*(read_residual(q, w) for w in witnesses[:4])))
        dims = (4, len(OFFSETS_MM), len(edge))
        r, c = residual.reshape(dims), clean.reshape(dims)
        for i, offset in enumerate(OFFSETS_MM):
            if offset == 10:
                continue
            label = 'surface' if offset == 0 else 'offset_20_to_60mm'
            for pair, decisions in audit_chunk(r[:, i], c[:, i]):
                for region, mask in [('interior', ~edge), ('boundary', edge)]:
                    totals[(region, label, ','.join(map(str, pair)))] += [int(mask.sum()), *[int((m & mask).sum()) for m in decisions]]
    assert n_anchors > 0
    return [dict(scene=scene, region=region, target=target, pair=pair, anchors=n_anchors,
                 **{name: int(value) for name, value in zip(VARS, counts)})
            for (region, target, pair), counts in totals.items()]


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tum', nargs='+', type=Path, required=True)
    p.add_argument('--graspnet', type=Path, required=True)
    p.add_argument('--refs', type=int, default=64)
    p.add_argument('--reference-counts', type=Path, help='Prior by_distance.csv to verify frozen totals')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--capture', action='store_true')
    args = p.parse_args()
    streams = [(t.name.removeprefix('rgbd_dataset_'), tum_frames(t, args.refs)) for t in args.tum]
    streams.extend((f'graspnet_{sid}_{sensor}', graspnet_frames(args.graspnet / f'scene_{sid}', sensor))
                   for sid in ('0017', '0114') for sensor in ('kinect', 'realsense'))
    rows = [row for scene, frames in tqdm(streams, desc='Sensor conditions') for row in run(scene, frames)]
    df = pd.DataFrame(rows)
    np.testing.assert_array_equal(df.four_free - df.two_free, df.promoted - df.reversed)
    if args.reference_counts:
        compare_previous(df, args.reference_counts)
    for name in VARS[1:]:
        df[f'{name}_rate'] = df[name] / df['queries']
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    report = df.query("target == 'surface' and region == 'boundary'").groupby('scene').agg(
        two_mean=('two_free_rate', 'mean'), two_min=('two_free_rate', 'min'),
        two_max=('two_free_rate', 'max'), four=('four_free_rate', 'first'),
        promoted=('promoted_rate', 'mean'), reversed=('reversed_rate', 'mean'))
    print((100 * report).round(3).to_string())
    if args.capture:
        import qualia
        ids = df[['scene', 'region', 'target', 'pair']].agg(':'.join, axis=1).tolist()
        receipt = await qualia.table('workshop-budget-ablation-v1', title='Paired decisions across all witness pairs').write(
            df.to_dict('records'), row_ids=ids)
        print(receipt['claim_id'], receipt['row_count'])


def compare_previous(df, path):
    prior = pd.read_csv(path).query("role == 'confirmation' and calibration != 'session' and method == 'two_clean_no_hit' and threshold_mm == 15 and reference == 'anchor' and offset_mm != 10").copy()
    prior['target'] = np.where(prior.offset_mm == 0, 'surface', 'offset_20_to_60mm')
    keys = ['scene', 'region', 'target']
    summary = prior.groupby(keys + ['views'])[['queries', 'free']].sum()
    measured = df[df.pair == '0,1'].set_index(keys).sort_index()
    for budget, name in [(2, 'two_free'), (4, 'four_free')]:
        expected = summary.xs(budget, level='views').sort_index()
        assert expected.index.equals(measured.index)
        np.testing.assert_array_equal(expected['queries'], measured['queries'])
        np.testing.assert_array_equal(expected['free'], measured[name])
    print('Frozen first-pair and full-set counts match at both budgets', flush=True)


if __name__ == '__main__':
    asyncio.run(main())
