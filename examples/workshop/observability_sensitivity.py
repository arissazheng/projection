"""Compute paired scene-level deltas from the frozen depth benchmark."""
import argparse
import asyncio
from pathlib import Path

import pandas as pd


def analyze(path):
    raw = pd.read_csv(path)
    sel = raw.query("role == 'confirmation' and rule == 'fixed_15mm' and method == 'two_clean_no_hit'").copy()
    sel['setup'] = sel.scene.str.replace(r'_(kinect|realsense)$', '', regex=True)
    rates = ['surface_false_rate', 'free_detection_rate']
    main = sel.query("calibration != 'session'").groupby(['setup', 'region', 'reference', 'views'])[rates].mean()
    diff_views = main.xs(4, level='views') - main.xs(2, level='views')
    retained = sel.query("views == 4 and calibration != 'session'").pivot(index=['scene', 'region'], columns='reference', values=['surface_n', 'free_n'])
    surface = retained['surface_n']['crosschecked'] / retained['surface_n']['anchor']
    air = retained['free_n']['crosschecked'] / retained['free_n']['anchor']
    sensitivity = sel.query("calibration != 'native' and views == 4 and reference == 'anchor'").set_index(['scene', 'region', 'calibration'])[rates]
    diff_cal = sensitivity.xs('session', level='calibration') - sensitivity.xs('nominal', level='calibration')
    rows = []
    for (setup, region, reference), row in diff_views.iterrows():
        rows.append(dict(setup=setup, region=region, reference=reference, contrast='four minus two views',
                         surface_delta=float(row.iloc[0]), free_delta=float(row.iloc[1])))
    for (setup, region), row in diff_cal.iterrows():
        rows.append(dict(setup=setup, region=region, reference='anchor', contrast='session minus nominal calibration',
                         surface_delta=float(row.iloc[0]), free_delta=float(row.iloc[1])))
    for (setup, region), rate in surface.items():
        rows.append(dict(setup=setup, region=region, reference='crosschecked', contrast='fraction retained',
                         surface_delta=float(rate), free_delta=float(air.loc[(setup, region)])))
    return pd.DataFrame(rows)


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--capture', action='store_true')
    args = p.parse_args()
    df = analyze(args.input)
    df.to_csv(args.output, index=False)
    print(df.groupby(['contrast', 'region', 'reference'])[['surface_delta', 'free_delta']].agg(['mean', 'min', 'max']).round(4).to_string())
    if args.capture:
        import qualia
        receipt = await qualia.table('workshop-observability-sensitivity-v1', title='Depth witness budget and reference sensitivity').write(
            df.to_dict('records'), row_ids=df[['setup', 'region', 'reference', 'contrast']].agg(':'.join, axis=1).tolist())
        print(receipt['claim_id'], receipt['row_count'])


if __name__ == '__main__':
    asyncio.run(main())
