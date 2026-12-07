"""Check the reproduced denominator/calls and print equal-scene guard effects."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('guard', type=Path)
    p.add_argument('pairs', type=Path)
    p.add_argument('hilo', type=Path)
    a = p.parse_args()
    g = pd.read_csv(a.guard)
    c = pd.read_csv(a.pairs).query("pair == '0,1'").copy()
    c['target'] = c.target.replace('offset_20_to_60mm', 'offset')
    h = pd.read_csv(a.hilo).query("reference == 'mesh' and method == 'fixed_two' and subset in ['0,1', '0,1,2,3'] and offset_mm != 10").copy()
    h['target'] = np.where(h.offset_mm == 0, 'surface', 'offset')
    h['region'] = h.region.str.removeprefix('mesh_')
    keys = ['scene', 'views', 'region', 'target']
    expected = pd.concat([c[['scene','region','target','queries','two_free']].rename(columns={'two_free':'free'}).assign(views=2),
                          c[['scene','region','target','queries','four_free']].rename(columns={'four_free':'free'}).assign(views=4),
                          h.groupby(keys, as_index=False)[['queries','free']].sum()])
    present = g.query("method == 'center_only'")[keys + ['queries', 'free']]
    pd.testing.assert_frame_equal(present.set_index(keys).sort_index(), expected.set_index(keys).sort_index())
    print(f'{len(present)} baseline cells matched exactly', flush=True)
    g['physical'] = g.scene.str.replace(r'_(kinect|realsense)$', '', regex=True)
    summary = g.query("region == 'boundary'").groupby(['reference', 'physical', 'views', 'method', 'target']).free_rate.mean()
    print((summary.groupby(level=['reference','views','method','target']).mean().unstack('target') * 100).round(3).to_string())
    print((summary.loc[:, :, 4, ['center_only','min_5','complete_5'], :].unstack('target') * 100).round(3).to_string())


if __name__ == '__main__':
    main()
