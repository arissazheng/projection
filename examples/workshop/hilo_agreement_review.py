"""Audit absolute HILO reference gaps and arc sensitivity on matched 0 mm probes."""
import argparse
import asyncio
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from hilo_shared_reference import (
    ANCHORS, COUNT_COLUMNS, SCENES, TOL, check_frozen, count, flags, read_scene, render_depth, stencil,
)

INDEX = ['scene', 'anchor_arc', 'population', 'stratum', 'reference_depth']
BOUNDARIES = ('mesh_boundary', 'sensor_boundary')
TABLE4 = 'sensor_stencil'
CLOSE15 = 'sensor_stencil_close15'
QUANTILES = (10, 25, 50, 75, 90, 95, 99)


def audit_arc(scene, arc, mesh, views):
    frame, measured, (fx, fy, cx, cy) = views[arc]
    rendered = render_depth(mesh, views[arc])
    v, u = np.mgrid[12:rendered.shape[0]-12:4, 12:rendered.shape[1]-12:4]
    native = (rendered[v, u] >= .25) & (rendered[v, u] <= 2.5)
    v, u = v[native], u[native]
    mesh_z, sensor_z = rendered[v, u], measured[v, u]
    mesh_patch, sensor_patch = stencil(rendered, v, u), stencil(measured, v, u)
    mesh_edge = (mesh_patch.min(axis=0) == 0) | (np.ptp(mesh_patch, axis=0) >= .035)
    sensor_edge = np.ptp(sensor_patch, axis=0) >= .035
    gap = np.abs(sensor_z - mesh_z)
    shared = (sensor_z >= .25) & (sensor_z <= 2.5)
    complete = shared & (sensor_patch.min(axis=0) >= .45) & (sensor_patch.max(axis=0) <= 3.)
    core = ~mesh_edge
    assert core.sum() >= 100 and np.median(gap[core]) <= .020
    assert ((sensor_z[core] > 0) & (gap[core] <= .030)).mean() >= .65
    rays = np.column_stack(((u - cx)/fx, (v - cy)/fy, np.ones(len(u))))
    witnesses = [views[(arc + shift) % 8] for shift in (1, -1, 2, -2)]
    mesh_flags = flags(rays, mesh_z, frame, witnesses)
    sensor_flags = flags(rays[shared], sensor_z[shared], frame, witnesses)
    populations = {'native_mesh': np.ones_like(shared), 'shared_center': shared, TABLE4: complete,
                   'sensor_stencil_close30': complete & (gap <= .030), CLOSE15: complete & (gap <= TOL)}
    basic = {'mesh_boundary': mesh_edge, 'mesh_interior': core}
    full = dict(all=np.ones_like(shared), **basic, sensor_boundary=sensor_edge, sensor_interior=~sensor_edge,
                both_boundary=mesh_edge & sensor_edge, mesh_only_boundary=mesh_edge & ~sensor_edge,
                sensor_only_boundary=core & sensor_edge, both_interior=core & ~sensor_edge)
    rows, gaps = [], []
    for population, eligible in populations.items():
        strata = basic if population == 'native_mesh' else full
        for stratum, region in strata.items():
            if population == 'shared_center' and stratum not in (*basic, 'all'):
                continue
            mask = eligible & region
            key = dict(scene=scene, anchor_arc=arc, population=population, stratum=stratum)
            rows.append(dict(**key, reference_depth='mesh', **count(mask, mesh_flags)))
            if population != 'native_mesh':
                rows.append(dict(**key, reference_depth='sensor', **count(mask[shared], sensor_flags)))
            if population in ('shared_center', TABLE4):
                gaps.append((key, gap[mask]))
    return rows, gaps


def gap_summary(gap):
    agreement = int(np.count_nonzero(gap <= TOL))
    quantiles = np.percentile(gap * 1000, QUANTILES, method='linear') if len(gap) else [np.nan] * len(QUANTILES)
    return dict(n=len(gap), agreement_le15=agreement, agreement_pct=100 * agreement / len(gap) if len(gap) else np.nan,
                **{f'p{p:02}_mm': value for p, value in zip(QUANTILES, quantiles)})


def summarize_gaps(gaps):
    pools, results = {}, []
    for key, gap in gaps:
        results.append(dict(**key, **gap_summary(gap)))
        pool_key = key['scene'], key['population'], key['stratum']
        pools.setdefault(pool_key, []).append(gap)
    for (scene, population, stratum), parts in pools.items():
        results.append(dict(scene=scene, anchor_arc='pooled', population=population, stratum=stratum,
                            **gap_summary(np.concatenate(parts))))
    return pd.DataFrame(results)


def summarize_contrasts(counts):
    rows = counts[counts.population.isin([TABLE4, CLOSE15]) & counts.stratum.isin(BOUNDARIES)]
    groups = ['scene', 'population', 'stratum']
    results = []
    for keys, group in rows.groupby(groups):
        variants = [('pooled', group)]
        variants += [(f'leave_out_{arc}', group[group.anchor_arc != arc]) for arc in ANCHORS]
        for label, subset in variants:
            totals = subset.groupby('reference_depth')[COUNT_COLUMNS].sum()
            mesh_n, sensor_n = totals.probes[['mesh', 'sensor']]
            assert mesh_n == sensor_n and mesh_n > 0
            net = 100 * (totals.four_free - totals.two_free) / totals.probes
            results.append(dict(zip(groups, keys), estimator=label, n=int(mesh_n), mesh_delta_pp=net.mesh,
                                sensor_delta_pp=net.sensor, sensor_minus_mesh_pp=net.sensor - net.mesh))
    contrasts = pd.DataFrame(results)
    loo = contrasts[contrasts.estimator != 'pooled'].groupby(groups)
    limits = loo[['mesh_delta_pp', 'sensor_delta_pp', 'sensor_minus_mesh_pp']].agg(['min', 'max'])
    limits.columns = [f'{col}_{stat}' for col, stat in limits.columns]
    pooled = contrasts.query("estimator == 'pooled'").drop(columns='estimator')
    return contrasts, pooled.merge(limits.reset_index(), on=groups, validate='one_to_one')


async def capture(summary, gaps):
    import qualia

    fields = {'mesh_delta_pp': 'mesh_four_minus_pair', 'sensor_delta_pp': 'sensor_four_minus_pair',
              'sensor_minus_mesh_pp': 'sensor_minus_mesh_delta'}
    records = [dict(study='hilo_agreement', capture=r.scene, stratum=f'{r.population}:{r.stratum}',
                    contrast=contrast, n=int(r.n), delta_pp=float(getattr(r, field)))
               for r in summary.itertuples(index=False) for field, contrast in fields.items()]
    ids = [':'.join(row[k] for k in ('study', 'capture', 'stratum', 'contrast')) for row in records]
    receipt = await qualia.table('workshop-strong-review').write(records, row_ids=ids)
    print('Review comparison:', receipt['claim_id'], receipt['row_count'])
    diag = gaps.query("anchor_arc == 'pooled' and stratum in ['mesh_boundary', 'mesh_interior', 'sensor_boundary', 'sensor_interior', 'all']")
    records = diag.drop(columns='anchor_arc').to_dict('records')
    ids = [':'.join(row[k] for k in ('scene', 'population', 'stratum')) for row in records]
    receipt = await qualia.table('workshop-hilo-depth-agreement-v1', title='Absolute reference gaps on shared HILO rays').write(records, row_ids=ids)
    print('Depth-gap diagnostics:', receipt['claim_id'], receipt['row_count'])


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--frozen-counts', required=True, type=Path, help='hilo_observability.py probe_counts.csv')
    parser.add_argument('--shared-counts', required=True, type=Path, help='hilo_shared_reference.py anchor_counts.csv')
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    counts, gaps = [], []
    for scene in SCENES:
        mesh, views = read_scene(args.root, scene)
        for arc in tqdm(ANCHORS, desc=scene):
            rows, diagnostics = audit_arc(scene, arc, mesh, views)
            counts.extend(rows)
            gaps.extend(diagnostics)
    per_arc = pd.DataFrame(counts)
    pd.testing.assert_series_equal(per_arc.four_free - per_arc.two_free, per_arc.promoted - per_arc.cancelled)
    check_frozen(per_arc, args.frozen_counts)
    expected = pd.read_csv(args.shared_counts).set_index(INDEX)[COUNT_COLUMNS].sort_index()
    obtained = per_arc[per_arc.population != CLOSE15].set_index(INDEX)[COUNT_COLUMNS].sort_index()
    pd.testing.assert_frame_equal(obtained, expected)
    print(f'Shared-reference baseline: all {len(obtained)} per-arc rows matched all five count columns.')
    diag = summarize_gaps(gaps)
    observed_close = per_arc.query('population == @CLOSE15 and reference_depth == "mesh"')
    baseline = diag[(diag.population == TABLE4) & (diag.anchor_arc != 'pooled')]
    key = ['scene', 'anchor_arc', 'stratum']
    np.testing.assert_array_equal(observed_close.set_index(key).probes.sort_index(),
                                  baseline.set_index(key).agreement_le15.sort_index())
    loo, summary = summarize_contrasts(per_arc)
    args.out.mkdir(parents=True, exist_ok=True)
    per_arc[per_arc.population.isin([TABLE4, CLOSE15])].to_csv(args.out / 'arc_counts.csv', index=False)
    diag.to_csv(args.out / 'gap_quantiles.csv', index=False, float_format='%.9f')
    loo.to_csv(args.out / 'leave_one_arc_out.csv', index=False, float_format='%.9f')
    summary.to_csv(args.out / 'table4_agreement.csv', index=False, float_format='%.9f')
    print(summary.round(3).to_string(index=False))
    if args.capture:
        await capture(summary, diag)


if __name__ == '__main__':
    asyncio.run(main())
