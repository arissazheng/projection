"""Cross HILO reference depths and boundary masks at shared 0 mm anchor pixels.

The two depths are alternative surface proxies, not interchangeable truth.
The measured center can be on background at a fitted object silhouette.
"""
import argparse
import asyncio
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from depth_observability import TOL
from hilo_observability import ANCHORS, SCENES, read_scene, render_depth
from room_explorer.support_ray_pilot import observe


COUNT_COLUMNS = ['probes', 'two_free', 'four_free', 'promoted', 'cancelled']


def stencil(depth, v, u):
    return np.stack([depth[v + dy, u + dx] for dy in (-2, 0, 2) for dx in (-2, 0, 2)])


def flags(rays, z, frame, witnesses):
    points = (rays * z[:, None]) @ frame[3].T + frame[2]
    errors, clean = map(np.stack, zip(*(observe(points, f, depth_image=d, intrinsics=k)
                                        for f, d, k in witnesses)))
    free, hits = clean & (errors > TOL), clean & (np.abs(errors) <= TOL)
    two = free[:2].all(axis=0)
    four = (free.sum(axis=0) >= 2) & ~hits.any(axis=0)
    promoted, cancelled = four & ~two, two & ~four
    np.testing.assert_array_equal(cancelled, two & hits[2:].any(axis=0))
    assert not np.any(promoted & ~free[2:].any(axis=0))
    return two, four, promoted, cancelled


def count(mask, decisions):
    return dict(zip(COUNT_COLUMNS, [int(mask.sum()), *[int((mask & d).sum()) for d in decisions]]))


def audit_anchor(scene, arc, mesh, views):
    frame, measured, (fx, fy, cx, cy) = views[arc]
    rendered = render_depth(mesh, views[arc])
    v, u = np.mgrid[12:rendered.shape[0]-12:4, 12:rendered.shape[1]-12:4]
    native = (rendered[v, u] >= .25) & (rendered[v, u] <= 2.5)
    v, u = v[native], u[native]
    r, d = rendered[v, u], measured[v, u]
    rpatch, dpatch = stencil(rendered, v, u), stencil(measured, v, u)
    mesh_edge = (rpatch.min(axis=0) == 0) | (np.ptp(rpatch, axis=0) >= .035)
    sensor_edge = np.ptp(dpatch, axis=0) >= .035
    dr = d - r
    checked = (d > 0) & (np.abs(dr) <= .030)
    core = ~mesh_edge
    med = np.median(np.abs(dr[core]))
    if not (core.sum() >= 100 and med <= .020 and checked[core].mean() >= .65):
        raise ValueError(f'{scene}, arc {arc}: did not meet the frozen alignment gate')
    shared = (d >= .25) & (d <= 2.5)
    complete = shared & (dpatch.min(axis=0) >= .45) & (dpatch.max(axis=0) <= 3.0)
    close = complete & checked
    rays = np.column_stack(((u-cx)/fx, (v-cy)/fy, np.ones(len(u))))
    witness_arcs = [(arc + shift) % 8 for shift in (1, -1, 2, -2)]
    witnesses = [views[j] for j in witness_arcs]
    mesh_decisions = flags(rays, r, frame, witnesses)
    sensor_decisions = flags(rays[shared], d[shared], frame, witnesses)
    rows = []

    def add(population, stratum, mask, reference, decisions):
        rows.append(dict(scene=scene, anchor_arc=arc, population=population, stratum=stratum,
                         reference_depth=reference, **count(mask, decisions)))

    for stratum, mask in [('mesh_boundary', mesh_edge), ('mesh_interior', core)]:
        add('native_mesh', stratum, mask, 'mesh', mesh_decisions)
    for population, eligible in [('shared_center', shared), ('sensor_stencil', complete),
                                 ('sensor_stencil_close30', close)]:
        strata = {'all': np.ones(len(r), dtype=bool), 'mesh_boundary': mesh_edge, 'mesh_interior': core}
        if population != 'shared_center':
            strata.update(sensor_boundary=sensor_edge, sensor_interior=~sensor_edge,
                          both_boundary=mesh_edge & sensor_edge, mesh_only_boundary=mesh_edge & ~sensor_edge,
                          sensor_only_boundary=core & sensor_edge, both_interior=core & ~sensor_edge)
        for name, region in strata.items():
            mask = eligible & region
            add(population, name, mask, 'mesh', mesh_decisions)
            add(population, name, mask[shared], 'sensor', sensor_decisions)

    coverage = []
    for region, mask in [('mesh_boundary', mesh_edge), ('mesh_interior', core)]:
        for domain, eligible in [('shared_center', shared), ('sensor_stencil', complete)]:
            selected = mask & eligible
            coverage.append(dict(scene=scene, anchor_arc=arc, stratum=region, population=domain,
                                 witness_arcs=','.join(map(str, witness_arcs)), native_mesh=int(mask.sum()),
                                 retained=int(selected.sum()),
                                 sensor_boundary=int((selected & sensor_edge).sum()) if domain == 'sensor_stencil' else None,
                                 sensor_nearer_gt15=int((selected & (dr < -TOL)).sum()),
                                 abs_agreement_le15=int((selected & (np.abs(dr) <= TOL)).sum()),
                                 sensor_farther_gt15=int((selected & (dr > TOL)).sum()),
                                 abs_agreement_le30=int((selected & checked).sum())))
    return rows, coverage


def check_frozen(df, path):
    views = {'0,1': 'two_free', '0,1,2,3': 'four_free'}
    expected = {}
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            if (row['offset_mm'] == '0' and row['reference'] == 'mesh' and
                    row['method'] == 'fixed_two' and row['subset'] in views):
                key = (row['scene'], int(row['anchor_arc']), row['region'], views[row['subset']])
                expected[key] = int(row['queries']), int(row['free'])
    comparisons = 0
    for row in df.query("population == 'native_mesh'").itertuples(index=False):
        for column in views.values():
            key = (row.scene, row.anchor_arc, row.stratum, column)
            assert (row.probes, getattr(row, column)) == expected[key], key
            comparisons += 1
    print(f'Frozen mesh baseline: {comparisons} per-anchor query and free-count comparisons passed.')


async def capture(pooled, coverage):
    import qualia

    subset = pooled.query("population in ['shared_center', 'sensor_stencil', 'sensor_stencil_close30'] and probes > 0")
    rows = [dict(study='hilo_reference', condition=r.scene, stratum=f'{r.population}:{r.stratum}',
                 comparison=f'{r.reference_depth}_symmetric_vs_four', probes=r.probes,
                 promoted_rate=r.promoted_rate, cancelled_rate=r.cancelled_rate,
                 two_rate=r.two_rate, four_rate=r.four_rate) for r in subset.itertuples(index=False)]
    ids = [f'{r["study"]}:{r["condition"]}:{r["stratum"]}:{r["comparison"]}' for r in rows]
    receipt = await qualia.table('workshop-boundary-sensitivity').write(rows, row_ids=ids)
    print('Shared comparison:', receipt['claim_id'], receipt['row_count'])
    details = [r for r in coverage if r['population'] == 'sensor_stencil']
    ids = [f'{r["scene"]}:{r["anchor_arc"]}:{r["stratum"]}' for r in details]
    receipt = await qualia.table('workshop-hilo-shared-coverage', title='Matched HILO reference coverage').write(details, row_ids=ids)
    print('Coverage:', receipt['claim_id'], receipt['row_count'])


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--scenes', nargs='+', choices=SCENES, default=SCENES)
    parser.add_argument('--frozen-counts', type=Path)
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    records, coverage = [], []
    for scene in args.scenes:
        mesh, views = read_scene(args.root, scene)
        for arc in tqdm(ANCHORS, desc=scene):
            rows, audit = audit_anchor(scene, arc, mesh, views)
            records.extend(rows)
            coverage.extend(audit)
    df = pd.DataFrame(records)
    np.testing.assert_array_equal(df.four_free - df.two_free, df.promoted - df.cancelled)
    index = ['scene', 'anchor_arc', 'population', 'stratum']
    paired_counts = df.query("population != 'native_mesh'").pivot(index=index, columns='reference_depth', values='probes')
    np.testing.assert_array_equal(paired_counts.mesh, paired_counts.sensor)
    if args.frozen_counts:
        check_frozen(df, args.frozen_counts)
    gains = ['two_free', 'four_free', 'promoted', 'cancelled']
    pooled = df.groupby(['scene', 'population', 'stratum', 'reference_depth'], as_index=False)[COUNT_COLUMNS].sum()
    for name, col in zip(['two_rate', 'four_rate', 'promoted_rate', 'cancelled_rate'], gains):
        pooled[name] = pooled[col].div(pooled.probes.where(pooled.probes > 0))
    pooled['delta_pp'] = 100 * (pooled.four_free - pooled.two_free).div(pooled.probes.where(pooled.probes > 0))
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / 'anchor_counts.csv', index=False)
    pd.DataFrame(coverage).to_csv(args.out / 'coverage.csv', index=False)
    pooled.to_csv(args.out / 'scene_rates.csv', index=False)
    print(pooled.query("population == 'sensor_stencil' and stratum in ['mesh_boundary', 'sensor_boundary']")
          [['scene', 'reference_depth', 'stratum', 'probes', 'two_rate', 'four_rate', 'delta_pp']].to_string(index=False))
    if args.capture:
        await capture(pooled, coverage)


if __name__ == '__main__':
    asyncio.run(main())
