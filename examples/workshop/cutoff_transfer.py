"""Select a 2-of-4 cutoff on Freiburg 1 alone, then evaluate frozen contrasts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from patch_observability import tum_frames
from vote_tradeoff import count_stream

BASELINE = (2, 2, 15)
FIELDS = ['surface_free', 'offset_free', 'surface_n', 'offset_n']


def select(dev):
    choices = dev.groupby(['views', 'votes', 'cutoff_mm'])[FIELDS].sum()
    choices['disagreement'] = choices.surface_free / choices.surface_n
    choices['detection'] = choices.offset_free / choices.offset_n
    target = choices.loc[BASELINE, 'disagreement']
    candidates = choices.loc[(4, 2)].copy()
    candidates = candidates.loc[candidates.index.to_series().between(15, 60)].reset_index()
    candidates['distance'] = (candidates.disagreement - target).abs()
    best = candidates.sort_values(['distance', 'detection', 'cutoff_mm'], ascending=[True, False, True]).iloc[0]
    return int(best.cutoff_mm), choices.reset_index()


def compare(data, cutoff):
    rng = np.random.default_rng(267)
    variants = {'baseline': BASELINE, 'fixed_count': (4, 2, 15),
                'higher_count': (4, 3, 15), 'development_match': (4, 2, cutoff)}
    results, draws, conditions = {}, {}, []
    for scene, group in data.groupby('scene'):
        wide = group.pivot(index='anchor', columns=['views', 'votes', 'cutoff_mm'], values=FIELDS)
        matrices = np.stack([wide.loc[:, [(f, *config) for f in FIELDS]].to_numpy()
                             for config in variants.values()], axis=1)
        n = len(matrices)
        sampled = rng.multinomial(n, np.repeat(1 / n, n), size=4000)
        totals = matrices.sum(axis=0)
        repetitions = np.einsum('ba,avr->bvr', sampled, matrices, optimize=True)
        assert (repetitions[:, :, 2:] > 0).all()
        results[scene] = totals[:, :2] / totals[:, 2:]
        draws[scene] = repetitions[:, :, :2] / repetitions[:, :, 2:]
        for policy, (v, q, mm), values in zip(variants, variants.values(), totals):
            conditions.append(dict(scene=scene, policy=policy, views=v, votes=q, cutoff_mm=mm,
                                   anchors=n, **dict(zip(FIELDS, map(int, values)))))
    capture = {scene: scene.split('_kinect')[0].split('_realsense')[0] for scene in results}
    unique = sorted(set(capture.values()))
    groups = {key: [s for s in capture if capture[s] == key] for key in unique}
    if len(unique) > 1:
        groups['equal_capture'] = list(results)
        groups['tum_only'] = [s for s in results if s.startswith('freiburg')]
    out = []
    for group, scenes in groups.items():
        # First average sensor directions within one physical capture.
        weight = np.array([1 / sum(capture[s] == capture[t] for t in scenes) for s in scenes])
        estimate = np.average([results[s] for s in scenes], weights=weight, axis=0)
        boot = np.average([draws[s] for s in scenes], weights=weight, axis=0)
        delta = boot - boot[:, :1]
        limites = np.quantile(delta, [.025, .975], axis=0) * 100
        for j, (name, rule) in enumerate(variants.items()):
            for k, metric in enumerate(('disagreement', 'detection')):
                out.append(dict(capture=group, policy=name, cutoff_mm=rule[2], metric=metric,
                                queries=sum(r[FIELDS[k+2]] for r in conditions if r['scene'] in scenes and r['policy'] == name),
                                rate_pct=100 * estimate[j,k], delta_pp=100 * (estimate[j,k]-estimate[0,k]),
                                lo_pp=limites[0,j,k], hi_pp=limites[1,j,k]))
    return pd.DataFrame(out), pd.DataFrame(conditions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--development', type=Path, required=True, help='Extracted TUM Freiburg 1 desk')
    p.add_argument('--evaluation-counts', type=Path, default=Path(__file__).with_name('vote_tradeoff_anchor_counts.csv.gz'))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.development.name != 'rgbd_dataset_freiburg1_desk':
        p.error('The development split must be Freiburg 1 desk')
    dev = pd.DataFrame(count_stream('freiburg1_desk', tum_frames(args.development, 64)))
    cutoff, grid = select(dev)
    print(f'Frozen development cutoff: {cutoff} mm', flush=True)
    evaluation = pd.read_csv(args.evaluation_counts)
    assert not evaluation.scene.str.contains('freiburg1').any()
    checks, counts = compare(evaluation, cutoff)
    dev_check, _ = compare(dev, cutoff)
    args.out.mkdir(parents=True, exist_ok=True)
    grid.to_csv(args.out / 'cutoff_development_grid.csv', index=False)
    pd.concat([dev_check, checks], ignore_index=True).to_csv(args.out / 'cutoff_transfer_rates.csv', index=False)
    counts.to_csv(args.out / 'cutoff_transfer_condition_counts.csv', index=False)
    print(checks.query("capture in ('equal_capture','tum_only')").round(3).to_string(index=False))


if __name__ == '__main__':
    main()
