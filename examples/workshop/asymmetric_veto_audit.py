"""Ablate the clean-neighborhood requirement for hits but not for free votes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from budget_selection_ablation import read_residual
from depth_observability import OFFSETS_MM, TOL, anchor_queries, ray_measurements
from patch_observability import graspnet_frames, tum_frames

COUNTS = ['queries', 'two_free', 'four_free', 'center_four_free', 'blocked_promotions', 'new_cancellations']


def decisions(residual, clean):
    free = clean & (residual > TOL)
    center_hit = np.isfinite(residual) & (np.abs(residual) <= TOL)
    clean_hit = clean & center_hit
    two = free[:2].all(axis=0)
    quorum = free.sum(axis=0) >= 2
    four = quorum & ~clean_hit.any(axis=0)
    center_four = quorum & ~center_hit.any(axis=0)
    assert not (two & center_hit[:2].any(axis=0)).any()
    assert not (center_four & ~four).any()
    return two, four, center_four, four & ~center_four & ~two, four & ~center_four & two


def records(condition, frames):
    for anchor, pose, depth, k, witnesses, _, sensor in tqdm(frames, desc=condition, leave=False):
        points, boundary = anchor_queries(depth, pose, k)
        if not len(boundary):
            continue
        if sensor is None:
            residual, clean = ray_measurements(points, witnesses[:4], k)
        else:
            residual, clean = map(np.stack, zip(*(read_residual(points, w) for w in witnesses[:4])))
        shape = (4, len(OFFSETS_MM), len(boundary))
        calls = decisions(residual.reshape(shape), clean.reshape(shape))
        for region, mask in [('boundary', boundary), ('interior', ~boundary)]:
            for target, indices in [('surface', [0]), ('offset_20_to_60mm', [i for i,m in enumerate(OFFSETS_MM) if m >= 20])]:
                counts = [int(mask.sum()) * len(indices), *[int(a[indices][:, mask].sum()) for a in calls]]
                yield dict(condition=condition, anchor=int(anchor), region=region, target=target,
                           **dict(zip(COUNTS, counts)))


def check(counts, file):
    keys = ['condition', 'region', 'target']
    frozen = pd.read_csv(file).query("pair == '0,1'").rename(columns={'scene':'condition'}).set_index(keys).sort_index()
    replay = counts.groupby(keys)[COUNTS[:3]].sum()
    pd.testing.assert_frame_equal(replay, frozen[COUNTS[:3]])
    np.testing.assert_array_equal(counts.four_free - counts.center_four_free,
                                  counts.blocked_promotions + counts.new_cancellations)


def summarize(counts):
    rng = np.random.default_rng(805)
    rows = []
    for (region, target), subset in counts.groupby(['region','target']):
        physical = {}
        for condition, group in subset.groupby('condition'):
            matrix = group[COUNTS].to_numpy()
            total = matrix.sum(axis=0)
            n = len(matrix)
            boot = rng.multinomial(n, np.full(n, 1/n), size=4000) @ matrix
            assert (boot[:, 0] > 0).all()
            capture = condition.removesuffix('_kinect').removesuffix('_realsense')
            physical.setdefault(capture, []).append((total, boot))
        per = {}
        for capture, members in physical.items():
            totals = np.stack([item[0] for item in members])
            boot = np.stack([item[1] for item in members])
            per[capture] = (int(totals[:,0].sum()),
                            (100 * totals[:,1:] / totals[:,:1]).mean(axis=0),
                            (100 * boot[:,:,1:] / boot[:,:,:1]).mean(axis=0))
        groups = {key: [key] for key in per}
        groups['equal_capture'] = list(per)
        groups['tum_only'] = [s for s in per if s.startswith('freiburg')]
        for group, members in groups.items():
            p = np.mean([per[s][1] for s in members], axis=0)
            draws = np.mean([per[s][2] for s in members], axis=0)
            lo, hi = np.quantile(draws[:,2] - draws[:,1], [.025,.975])
            rows.append(dict(capture=group, region=region, target=target, n=sum(per[s][0] for s in members),
                             **{f'{k}_pct': v for k,v in zip(COUNTS[1:], p)}, clean_budget_pp=p[1]-p[0],
                             center_budget_pp=p[2]-p[0], veto_effect_pp=p[2]-p[1], lo_pp=lo, hi_pp=hi))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tum', nargs=3, required=True, type=Path)
    p.add_argument('--graspnet', required=True, type=Path)
    p.add_argument('--frozen', type=Path, default=Path(__file__).with_name('budget_pair_rates.csv'))
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    streams = [(s.name.removeprefix('rgbd_dataset_'), tum_frames(s, 64)) for s in args.tum]
    streams += [(f'graspnet_{s}_{k}', graspnet_frames(args.graspnet / f'scene_{s}', k))
                for s in ('0017','0114') for k in ('kinect','realsense')]
    counts = pd.DataFrame([r for condition, frames in streams for r in records(condition, frames)])
    check(counts, args.frozen)
    rates = summarize(counts)
    args.out.mkdir(parents=True, exist_ok=True)
    counts.to_csv(args.out/'asymmetric_veto_anchor_counts.csv', index=False)
    rates.to_csv(args.out/'asymmetric_veto_rates.csv', index=False)
    print(rates.query("capture == 'equal_capture'").round(3).to_string(index=False))


if __name__ == '__main__':
    main()
