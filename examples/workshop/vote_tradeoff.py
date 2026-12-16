"""Audit vote-count and cutoff choices on matched public RGB-D probes."""
import argparse
import asyncio
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from budget_selection_ablation import read_residual, ray_measurements, anchor_queries
from depth_observability import OFFSETS_MM, THRESHOLDS_MM, TOL
from patch_observability import graspnet_frames, tum_frames

RULES = ((2, 2), (4, 2), (4, 3), (4, 4))


def count_stream(scene, frames):
    for anchor, pose, depth, k, witnesses, _, sensor in tqdm(frames, desc=scene, leave=False):
        points, edge = anchor_queries(depth, pose, k)
        if not len(edge):
            continue
        if sensor is None:
            residual, clean = ray_measurements(points, witnesses[:4], k)
        else:
            residual, clean = map(np.stack, zip(*(read_residual(points, w) for w in witnesses[:4])))
        residual, clean = [a.reshape(4, len(OFFSETS_MM), -1) for a in (residual, clean)]
        for views, votes in RULES:
            r, c = residual[:views], clean[:views]
            contact = (c & (np.abs(r) <= TOL)).any(axis=0)
            score = np.sort(np.where(c, r, -np.inf), axis=0)[-votes]
            surface = score[0, edge & ~contact[0]]
            probes = [j for j, mm in enumerate(OFFSETS_MM) if mm >= 20]
            offset = score[probes][:, edge][~contact[probes][:, edge]]
            for cutoff in THRESHOLDS_MM:
                yield dict(scene=scene, anchor=anchor, views=views, votes=votes, cutoff_mm=cutoff,
                           surface_n=int(edge.sum()), offset_n=int(edge.sum()) * len(probes),
                           surface_free=int((surface > cutoff / 1000).sum()),
                           offset_free=int((offset > cutoff / 1000).sum()))


def summarize(counts):
    rng = np.random.default_rng(457)
    keys = ['views', 'votes', 'cutoff_mm']
    values = ['surface_free', 'offset_free', 'surface_n', 'offset_n']
    draws, estimates, details = [], [], []
    for scene, group in counts.groupby('scene'):
        wide = group.pivot(index='anchor', columns=keys, values=values)
        data = np.stack([wide[name].to_numpy() for name in values], axis=-1)
        n = len(wide)
        sampled = rng.multinomial(n, np.full(n, 1 / n), size=4000)
        totals = np.einsum('ba,akr->bkr', sampled, data, optimize=True)
        total = data.sum(axis=0)
        assert (total[:, 2:] > 0).all()
        physical = scene.rsplit('_', 1)[0] if scene.startswith('graspnet_') else scene
        ratio = total[:, :2] / total[:, 2:]
        valid = np.all(totals[:, :, 2:] > 0, axis=(1, 2))
        if not valid.all():
            raise ValueError(f'Anchor bootstrap generated an empty condition: {scene}')
        draws.append((physical, totals[:, :, :2] / totals[:, :, 2:]))
        estimates.append((physical, ratio))
        for j, labels in enumerate(wide[values[0]].columns):
            details.append(dict(zip(keys, labels), condition=scene, capture=physical, anchors=n,
                                **dict(zip(values, map(int, total[j])))))
    captures = sorted({p for p, _ in estimates})
    pooled = [np.mean([x for p, x in estimates if p == s], axis=0) for s in captures]
    reps = [np.mean([x for p, x in draws if p == s], axis=0) for s in captures]
    avg = np.mean(pooled, axis=0)
    boot = np.mean(reps, axis=0)
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    summary = []
    for j, labels in enumerate(wide[values[0]].columns):
        paired = boot[:, j] - boot[:, list(wide[values[0]].columns).index((2, 2, labels[2]))]
        delta_lo, delta_hi = np.quantile(paired, [.025, .975], axis=0)
        row = dict(zip(keys, labels))
        for i, metric in enumerate(('disagreement', 'detection')):
            row.update({metric: avg[j, i], f'{metric}_lo': lo[j, i], f'{metric}_hi': hi[j, i],
                        f'{metric}_delta_lo': delta_lo[i], f'{metric}_delta_hi': delta_hi[i]})
        summary.append(row)
    return pd.DataFrame(summary), pd.DataFrame(details)


def check_frozen(details, filename):
    prior = pd.read_csv(filename).query("region == 'boundary' and pair == '0,1'")
    counts = prior.pivot(index='scene', columns='target')
    for views, votes, field in [(2, 2, 'two_free'), (4, 2, 'four_free'), (4, 3, 'three_of_four'), (4, 4, 'all_four')]:
        actual = details.query('views == @views and votes == @votes and cutoff_mm == 15').set_index('condition').sort_index()
        for label, target in [('surface', 'surface'), ('offset', 'offset_20_to_60mm')]:
            pd.testing.assert_series_equal(actual[f'{label}_free'], counts[field][target], check_names=False)
            pd.testing.assert_series_equal(actual[f'{label}_n'], counts['queries'][target], check_names=False)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tum', nargs=3, required=True, type=Path)
    parser.add_argument('--graspnet', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--frozen', required=True, type=Path)
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    streams = [(p.name.removeprefix('rgbd_dataset_'), tum_frames(p, 64)) for p in args.tum]
    streams += [(f'graspnet_{s}_{k}', graspnet_frames(args.graspnet / f'scene_{s}', k))
                for s in ('0017', '0114') for k in ('kinect', 'realsense')]
    counts = pd.DataFrame([row for scene, frames in streams for row in count_stream(scene, frames)])
    summary, details = summarize(counts)
    check_frozen(details, args.frozen)
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / 'vote_tradeoff_rates.csv', index=False)
    details.to_csv(args.out / 'vote_tradeoff_counts.csv', index=False)
    counts.to_csv(args.out / 'vote_tradeoff_anchor_counts.csv.gz', index=False,
                  compression={'method': 'gzip', 'mtime': 0})
    print(summary.query('cutoff_mm == 15').to_string(index=False))
    if args.capture:
        import qualia
        aggregate = summary.assign(level='capture_average', condition='all', capture='all')
        conditional = details.assign(level='sensor_condition', disagreement=details.surface_free / details.surface_n,
                                     detection=details.offset_free / details.offset_n)
        rows = pd.concat([aggregate, conditional], ignore_index=True)
        ids = rows[['level', 'condition', 'views', 'votes', 'cutoff_mm']].astype(str).agg(':'.join, axis=1)
        receipt = await qualia.table('workshop-vote-tradeoff', title='Boundary disagreement and detection by vote rule').write(
            rows.astype(object).where(rows.notna(), None).to_dict('records'), row_ids=ids.tolist())
        print(receipt)


if __name__ == '__main__':
    asyncio.run(main())
