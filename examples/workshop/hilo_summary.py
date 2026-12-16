"""Summarize fitted mesh-ray decisions by scene with a paired two-view control."""
import argparse
import asyncio
from pathlib import Path

import pandas as pd

KEY = ['scene', 'reference', 'region', 'views', 'subset', 'method']


def summarize(path):
    data = pd.read_csv(path, dtype={'subset': str})
    assert (data['queries'] >= data['free']).all()
    assert not data.duplicated(KEY + ['anchor_arc', 'offset_mm']).any()
    rates = data.assign(target=data.offset_mm.map(lambda z: 'surface' if z == 0 else 'offset'))
    rates = rates.loc[rates.offset_mm != 10].groupby(KEY + ['target'], as_index=False)[['queries', 'free']].sum()
    rates = rates.loc[rates.queries > 0].copy()
    rates['rate'] = rates['free'] / rates['queries']
    stats = rates.groupby(['scene', 'reference', 'region', 'views', 'method', 'target'], as_index=False).agg(
        rate=('rate', 'mean'), subpairs=('subset', 'size'), total_queries=('queries', 'sum'))
    stats['subset_policy'] = 'mean_all_pairs'
    balanced = rates[rates.subset.isin(['0,1', '0,1,2,3'])].drop(columns='subset')
    balanced['subpairs'] = 1
    balanced['subset_policy'] = 'symmetric_nearest'
    return pd.concat([stats, balanced.rename(columns={'queries': 'total_queries'}).drop(columns='free')], ignore_index=True)


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--capture', action='store_true')
    p.add_argument('--capture-audit', action='store_true')
    args = p.parse_args()
    df = summarize(args.input)
    df.to_csv(args.output, index=False)
    label = ['scene', 'reference', 'region', 'method', 'target', 'subset_policy']
    focus = df.query("reference == 'mesh' and subset_policy == 'symmetric_nearest'")
    print((100 * focus.pivot(index=['scene', 'region', 'method'], columns=['target', 'views'], values='rate')).round(2).to_string())
    if args.capture:
        import qualia
        receipt = await qualia.table('workshop-hilo-scene-contrasts-v1', title='Fitted object-scan free-space rates').write(
            df.to_dict('records'), row_ids=df[label + ['views']].astype(str).agg(':'.join, axis=1).tolist())
        print(receipt['claim_id'], receipt['row_count'])
    if args.capture_audit:
        import qualia
        audit = pd.read_csv(args.input.with_name('mesh_audit.csv'))
        receipt = await qualia.table('workshop-hilo-alignment-v1', title='Fitted object-scan alignment checks').write(
            audit.to_dict('records'), row_ids=(audit['scene'] + ':' + audit['anchor_arc'].astype(str)).tolist())
        print(receipt['claim_id'], receipt['row_count'])


if __name__ == '__main__':
    asyncio.run(main())
