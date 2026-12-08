"""Summarize veto_gate_ablation.py counts: rates, paired anchor intervals, frontier gains.

python examples/workshop/veto_gate_summary.py \
  examples/workshop/veto_gate_anchor_counts.csv.gz examples/workshop/veto_gate_rates.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = {'surface': 'disagreement', 'offset_20_to_60mm': 'detection'}


def rates(counts):
    counts = counts.assign(region=counts.stratum.where(counts.stratum == 'interior', 'boundary'))
    g = counts.groupby(['split', 'scene', 'region', 'target', 'gate', 'rule', 'cutoff_mm'])[['queries', 'free']].sum()
    g['rate'] = 100 * g.free / g.queries
    # Each recording gets equal weight within its split.
    return g.rate.groupby(['split', 'region', 'target', 'gate', 'rule', 'cutoff_mm']).mean()


def frontier_gain(r):
    """Detection of a relaxed-veto policy minus the best frozen-veto detection at no higher disagreement."""
    rows = []
    for (split, region), x in r.groupby(['split', 'region']):
        x = x.droplevel(['split', 'region']).unstack('target').rename(columns=TARGETS)
        frozen = x.loc['clean']
        for gate in ('center', 'neighbor'):
            for rule in ('2of2', '2of4', '3of4', '4of4'):
                p = x.loc[(gate, rule, 15)]
                best = frozen[frozen.disagreement <= p.disagreement + 1e-9].detection.max()
                rows.append(dict(split=split, region=region, gate=gate, rule=rule, cutoff_mm=15,
                                 disagreement=p.disagreement, detection=p.detection,
                                 frozen_envelope_detection=best, frontier_gain_pp=p.detection - best))
    return pd.DataFrame(rows)


def contrasts(counts, draws=2000, seed=0):
    """Paired anchor resamples within recording, shared across policies (evaluation split only)."""
    c = counts[(counts.split == 'evaluation') & (counts.cutoff_mm == 15)].copy()
    c['region'] = c.stratum.where(c.stratum == 'interior', 'boundary')
    a = c.groupby(['scene', 'anchor', 'region', 'target', 'gate', 'rule'])[['queries', 'free']].sum()
    pairs = {'fixed quorum, frozen veto': (('clean', '2of4'), ('clean', '2of2')),
             'fixed quorum, neighborhood veto': (('neighbor', '2of4'), ('neighbor', '2of2')),
             'fixed quorum, center veto': (('center', '2of4'), ('center', '2of2')),
             'neighborhood 2of4 vs frozen 2of2': (('neighbor', '2of4'), ('clean', '2of2')),
             'neighborhood 3of4 vs frozen 3of4': (('neighbor', '3of4'), ('clean', '3of4'))}
    rng = np.random.default_rng(seed)
    scenes = sorted(c.scene.unique())
    rows = []
    for region in ('boundary', 'interior'):
        for target, metric in TARGETS.items():
            arrays = {}
            for scene in scenes:
                x = a.xs((scene, region, target), level=['scene', 'region', 'target'])
                anchors = x.index.get_level_values('anchor').unique()
                arrays[scene] = {pol: x.xs(pol, level=['gate', 'rule']).reindex(anchors)[['free', 'queries']].to_numpy()
                                 for pol in {p for pr in pairs.values() for p in pr}}
            idx_full = {s: np.arange(len(next(iter(arrays[s].values())))) for s in scenes}
            boots = [{s: rng.integers(0, len(i), len(i)) for s, i in idx_full.items()} for _ in range(draws)]

            def value(idx, pol):
                return np.mean([100 * arrays[s][pol][i, 0].sum() / arrays[s][pol][i, 1].sum() for s, i in idx.items()])
            for name, (new, old) in pairs.items():
                est = value(idx_full, new) - value(idx_full, old)
                dist = [value(b, new) - value(b, old) for b in boots]
                rows.append(dict(region=region, metric=metric, contrast=name, delta_pp=est,
                                 lo_pp=np.percentile(dist, 2.5), hi_pp=np.percentile(dist, 97.5)))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('counts', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    counts = pd.read_csv(args.counts)
    r = rates(counts)
    r.unstack('target').rename(columns=TARGETS).reset_index().to_csv(args.out, index=False)
    f = frontier_gain(r)
    f.to_csv(args.out.with_name(args.out.stem.replace('rates', 'frontier') + '.csv'), index=False)
    k = contrasts(counts)
    k.to_csv(args.out.with_name(args.out.stem.replace('rates', 'contrasts') + '.csv'), index=False)
    pd.set_option('display.width', 160)
    print(f.round(2).to_string(index=False))
    print(k.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
