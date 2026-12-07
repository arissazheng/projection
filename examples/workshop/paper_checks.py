"""Rebuild the main transition and operating-point tables without raw depth."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from vote_tradeoff import summarize


def capture_key(condition):
    return condition.str.replace(r'_(kinect|realsense)$', '', regex=True)


def transition_table(path):
    rates = pd.read_csv(path)
    np.testing.assert_array_equal(rates.four_free - rates.two_free, rates.promoted - rates.reversed)
    rates['capture'] = capture_key(rates.scene)
    fields = ['two_free_rate', 'four_free_rate', 'promoted_rate', 'reversed_rate']
    out = rates.groupby(['region', 'target', 'pair', 'capture'], as_index=False)[fields].mean()
    out['change'] = out.four_free_rate - out.two_free_rate
    return out


def operating_points(path):
    counts = pd.read_csv(path)
    counts['disagreement'] = counts.surface_free / counts.surface_n
    counts['detection'] = counts.offset_free / counts.offset_n
    keys = ['views', 'votes', 'cutoff_mm']
    metrics = ['disagreement', 'detection']
    capture = counts.groupby(['capture', *keys])[metrics].mean()
    baseline = capture.xs((2, 2, 15), level=keys)
    d = capture.subtract(baseline, level='capture').reset_index()
    d['omitted_capture'] = 'none'
    estimates = [d.assign(capture='equal-capture average').groupby(['capture', 'omitted_capture', *keys], as_index=False)[metrics].mean()]
    for name in sorted(d.capture.unique()):
        leave_one_out = d.loc[d.capture != name].groupby(keys, as_index=False)[metrics].mean()
        estimates.append(leave_one_out.assign(capture='equal-capture average', omitted_capture=name))
    return pd.concat([d, *estimates], ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).parent)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    root = args.root
    anchor = pd.read_csv(root / 'vote_tradeoff_anchor_counts.csv.gz')
    summary, details = summarize(anchor)
    pd.testing.assert_frame_equal(summary, pd.read_csv(root / 'vote_tradeoff_rates.csv'))
    pd.testing.assert_frame_equal(details, pd.read_csv(root / 'vote_tradeoff_counts.csv'))
    transitions = transition_table(root / 'budget_pair_rates.csv')
    at_pair = transitions.query("pair == '0,1'").groupby(['region', 'target']).mean(numeric_only=True)
    surface = transitions.query("target == 'surface' and region == 'boundary'")
    assert (surface.change > 0).all()
    print('Prespecified pair; equal-capture percentage rates and pp changes:')
    print((100 * at_pair).round(3).to_string())
    print('Boundary offset-detection increases across all pairs:', bool((transitions.query("target != 'surface' and region == 'boundary'").change > 0).all()))
    operating = operating_points(root / 'vote_tradeoff_counts.csv')
    print('3 of 4 minus 2 of 2, percentage points:')
    selected = operating.query('views == 4 and votes == 3 and cutoff_mm == 15')
    print(selected.assign(disagreement=100 * selected.disagreement, detection=100 * selected.detection).to_string(index=False))
    args.out.mkdir(parents=True, exist_ok=True)
    transitions.to_csv(args.out / 'paper_transitions.csv', index=False)
    operating.to_csv(args.out / 'paper_operating_deltas.csv', index=False)


if __name__ == '__main__':
    main()
