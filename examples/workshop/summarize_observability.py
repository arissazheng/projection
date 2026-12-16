"""Freeze a 0.5% surface-veto budget on development and transfer it unchanged."""
import argparse
import asyncio
from pathlib import Path

import numpy as np
import pandas as pd

GROUP = ['scene', 'role', 'calibration', 'region', 'reference', 'views', 'method', 'threshold_mm']
PAIR = ['region', 'reference', 'views', 'method']
DESIGN_FPR = .005
PRIMARY_FREE = (20, 30, 40, 60)


def summarize(paths):
    counts = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    assert (counts['free'] <= counts.scoreable).all()
    assert (counts.scoreable <= counts.queries).all()
    assert not counts.duplicated(GROUP + ['anchor', 'offset_mm']).any()
    pop = counts.groupby(GROUP + ['offset_mm'], sort=True)[['queries', 'free', 'scoreable']].sum().reset_index()
    base = pop.query('offset_mm == 0').rename(columns={'queries': 'surface_n', 'free': 'surface_vetoes',
                                                       'scoreable': 'surface_scoreable'}).drop(columns='offset_mm')
    distances = pop.query('offset_mm in @PRIMARY_FREE').groupby(GROUP, as_index=False)[['queries', 'free', 'scoreable']].sum()
    rates = base.merge(distances.rename(columns={'queries': 'free_n', 'free': 'free_detected',
                                                'scoreable': 'free_scoreable'}), on=GROUP, validate='one_to_one')
    rates['surface_false_rate'] = rates.surface_vetoes / rates.surface_n
    rates['free_detection_rate'] = rates.free_detected / rates.free_n
    rates['free_scoreable_rate'] = rates.free_scoreable / rates.free_n
    assert rates[['surface_false_rate', 'free_detection_rate', 'free_scoreable_rate']].notna().all().all()
    return pop, rates


def pick_thresholds(rates):
    dev = rates.query("role == 'development' and calibration == 'nominal' and reference == 'anchor'")
    assert dev.scene.nunique() == 1
    eligible = dev.assign(meets=dev.surface_false_rate <= DESIGN_FPR)
    order = eligible.sort_values(['meets', 'free_detection_rate', 'surface_false_rate', 'threshold_mm'],
                                 ascending=[False, False, True, True])
    # No-method setting is represented by an explicit never-veto policy if no
    # threshold met the constraint; no test labels change the threshold.
    selected = order.drop_duplicates(PAIR)[PAIR + ['threshold_mm', 'meets']].copy()
    selected.loc[~selected.meets, 'threshold_mm'] = 101
    return selected.drop(columns='meets')


def select(rates, thresholds):
    fixed = rates[rates.threshold_mm == 15]
    abstain = fixed.copy()
    abstain['threshold_mm'] = 101
    abstain[['surface_vetoes', 'free_detected', 'surface_false_rate', 'free_detection_rate']] = 0
    calibrated = pd.concat([rates, abstain]).merge(thresholds.drop(columns='reference'),
                     on=['region', 'views', 'method', 'threshold_mm'], validate='many_to_one')
    return pd.concat([fixed.assign(rule='fixed_15mm'),
                      calibrated.assign(rule='dev_0.5pct')], ignore_index=True)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    pop, rates = summarize(args.paths)
    key = select(rates, pick_thresholds(rates))
    args.out.mkdir(parents=True, exist_ok=True)
    pop.to_csv(args.out / 'by_distance.csv', index=False)
    rates.to_csv(args.out / 'by_cutoff.csv', index=False)
    key.to_csv(args.out / 'selected_policies.csv', index=False)
    cols = ['scene', 'method', 'threshold_mm', 'surface_n', 'free_n', 'surface_false_rate', 'free_detection_rate']
    print(key.query("role == 'confirmation' and calibration != 'session' and region == 'boundary' and reference == 'anchor' and views == 4 and rule == 'dev_0.5pct'")[cols].to_string(index=False))
    if args.capture:
        import qualia
        records = key.query("role == 'confirmation' and calibration != 'session' and views == 4").to_dict('records')
        table = qualia.table('workshop-depth-observability-v1', title='Held-out depth observability by sequence')
        row_ids = [':'.join(str(r[k]) for k in ['scene', 'region', 'reference', 'method', 'rule']) for r in records]
        print(await table.write(records, row_ids=row_ids))


if __name__ == '__main__':
    asyncio.run(main())
