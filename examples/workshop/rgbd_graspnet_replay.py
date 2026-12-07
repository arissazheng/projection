"""Partial-label measured-depth diagnostic using the frozen support selectors.

Run with PYTHONPATH=projection-pilot. A JSON spec records visual pair labels and
view selection independently of the selector. Unknown carry outcomes are excluded.
"""
from __future__ import annotations

import argparse
import asyncio
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat

from room_explorer import camera_geometry, carry_replay, contact_patch, contact_plane
from room_explorer import support_ray_pilot as rays
from room_explorer.thin_support_pilot import local_graph


def prepare(scene_root, spec):
    ref, *witnesses = spec['frames']
    source = scene_root / spec['scene'] / spec['sensor']
    poses = np.load(source / 'cam0_wrt_table.npy') @ np.load(source / 'camera_poses.npy')
    k = np.load(source / 'camK.npy')
    intrinsics = (k[0, 0], k[1, 1], k[0, 2], k[1, 2])
    views = []
    for frame in (ref, *witnesses):
        meta = loadmat(source / 'meta' / f'{frame:04}.mat')
        # RealSense frame metadata rounds the released camera matrix to 0.01 px.
        np.testing.assert_allclose(meta['intrinsic_matrix'], k, rtol=0., atol=.00501)
        rotation = poses[frame, :3, :3]
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
        assert np.linalg.det(rotation) > .999
        depth = np.asarray(Image.open(source / 'depth' / f'{frame:04}.png'), float)
        depth /= meta['factor_depth'].item()
        views.append((frame, depth, poses[frame, :3, 3], rotation))
    if len(witnesses) < 2 or min(np.linalg.norm(a[2] - b[2]) for a, b in combinations(views, 2)) < .035:
        raise ValueError('Require a reference plus two position-separated witnesses')
    _, depth, position, rotation = views[0]
    with Image.open(source / 'rgb' / f'{ref:04}.png') as color:
        if color.size != depth.shape[::-1]:
            raise ValueError('RGB and depth have different grids')
    labels = np.asarray(Image.open(source / 'label' / f'{ref:04}.png'))
    if labels.shape != depth.shape:
        raise ValueError('Mask and depth have different grids')
    valid = (depth > .35) & (depth < 4.)

    def world(mask):
        _, xyz = camera_geometry.backproject_depth(depth, k, mask=mask & valid)
        return xyz @ rotation.T + position

    def polygon(vertices):
        return carry_replay.poly_mask(vertices, depth.shape, spec['annotation_resolution'])

    patch = world(polygon(spec['table_patch']) & (labels == 0))[::12]
    if len(patch) < 100:
        raise ValueError('Table alignment patch has insufficient depth')
    table_z = np.median(patch[:, 2])
    if position[2] <= table_z or np.median(abs(patch[:, 2] - table_z)) > .015:
        raise ValueError('Table-frame up or tabletop planarity check failed')
    checks = []
    for view in views[1:]:
        residual, clean = rays.observe(patch, view, depth_image=view[1], intrinsics=intrinsics)
        within = float(np.mean(clean & (abs(residual) <= .030)))
        error = float(np.median(abs(residual[clean])) * 1000) if clean.any() else None
        checks.append(dict(scene=spec['scene'], witness=int(view[0]),
                           baseline_m=float(np.linalg.norm(view[2] - position)),
                           within_30mm_fraction=within, median_error_mm=error,
                           passed=bool(error is not None and within >= .50 and error <= 15)))
    origin = np.array([0., 0., table_z])
    tabletop = world(polygon(spec['table_outline']) & (labels == 0)) - origin
    names = {int(mask_id): name for name, mask_id in spec['object_labels'].items()}
    raw = {names.get(int(mask_id), f'mask_{mask_id}'): world(labels == mask_id) - origin
           for mask_id in np.unique(labels) if mask_id != 0}
    points = {name: cloud for name, cloud in raw.items() if len(cloud) >= 20}
    if not set(names.values()) <= points.keys():
        raise ValueError('A labelled object has too little reference depth')
    points['desk'] = tabletop[np.abs(tabletop[:, 2]) < .018]
    boxes = {name: np.percentile(cloud, (2, 98), axis=0) for name, cloud in points.items()}
    # Intersect the visible tabletop outline with the fitted z plane. Keep the
    # same desk lower/upper height convention as the frozen TUM levelled boxes.
    uv = np.asarray(spec['table_outline']) * (np.asarray(depth.shape[::-1]) / spec['annotation_resolution'])
    local_rays = np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(k).T @ rotation.T
    outline = position + local_rays * ((table_z - position[2]) / local_rays[:, 2, None])
    boxes['desk'] = np.array([np.r_[outline[:, :2].min(0), -.12], np.r_[outline[:, :2].max(0), 0.]])
    qualified = [view for view, check in zip(views[1:], checks) if check['passed']]
    assess = contact_patch.verifier(origin, qualified, depth_loader=lambda view: view[1], intrinsics=intrinsics)
    return checks, points, boxes, assess, {name: len(cloud) for name, cloud in raw.items()}


def compare(scene, spec, points, boxes, assess):
    methods = {'levelled_box': carry_replay.infer(boxes), 'contact_plane': contact_plane.graph(boxes, points),
               'local_single': local_graph(boxes, points),
               'local_gap_veto': local_graph(boxes, points, verify_patch=assess)}
    labelled = {(pair['target'], pair['move']): pair['follows'] for pair in spec['pairs']}
    baseline_gates = {(e['child'], e['candidate']) for e in methods['local_single'][1] if e['eligible']}
    patch_states = {(e['child'], e['candidate']): e['state'] for e in methods['local_gap_veto'][1] if 'state' in e}
    hard_negatives = sum((pair in baseline_gates) and follows is False for pair, follows in labelled.items())
    all_edges, scores, pair_rows = [], [], []
    for method, (parents, edges) in methods.items():
        for edge in edges:
            pair = (edge['child'], edge['candidate'])
            edge_fields = {k: v.item() if isinstance(v, np.generic) else v for k, v in edge.items()}
            all_edges.append(dict(scene=scene, method=method, **edge_fields,
                                  chosen=parents[edge['child']] == edge['candidate'],
                                  truth='unknown' if labelled.get(pair) is None else str(labelled[pair]).lower()))
        predicted = {pair: pair[0] in carry_replay.carried(pair[1], parents) for pair in labelled}
        if method == 'local_single':
            for pair, expected in labelled.items():
                pair_rows.append(dict(scene=scene, target=pair[0], move=pair[1],
                                      truth='unknown' if expected is None else str(expected).lower(),
                                      local_gate=pair in baseline_gates, patch_state=patch_states.get(pair, 'not_assessed'),
                                      local_carry=predicted[pair],
                                      gap_carry=pair[0] in carry_replay.carried(pair[1], methods['local_gap_veto'][0])))
        known_moves = sorted({pair[1] for pair, expected in labelled.items() if expected is not None})
        if not known_moves:
            continue
        outcomes = [[(expected, predicted[pair]) for pair, expected in labelled.items()
                     if pair[1] == move and expected is not None] for move in known_moves]
        scores.append(dict(scene=scene, method=method, truth_scope='visual_pair_subset',
                           n_moves=len(known_moves), missed=sum(t and not p for group in outcomes for t, p in group),
                           unintended=sum(p and not t for group in outcomes for t, p in group),
                           exact=sum(all(t == p for t, p in group) for group in outcomes),
                           hard_negative_edges=hard_negatives))
    return scores, all_edges, pair_rows


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene_root', type=Path)
    parser.add_argument('specs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    specs = json.loads(args.specs.read_text())
    records = dict(checks=[], scores=[], pairs=[], edges=[], sample_counts={})
    for spec in specs:
        scene = spec['scene']
        checks, points, boxes, assess, counts = prepare(args.scene_root, spec)
        records['checks'].extend(checks)
        records['sample_counts'][scene] = counts
        if sum(c['passed'] for c in checks) >= 2:
            scores, edges, pairs = compare(scene, spec, points, boxes, assess)
            records['scores'].extend(scores)
            records['edges'].extend(edges)
            records['pairs'].extend(pairs)
    args.output.write_text(json.dumps(records, indent=2) + '\n')
    print(json.dumps({k: records[k] for k in ('checks', 'scores', 'pairs')}, indent=2))
    if args.capture:
        import qualia

        row_specs = (
            ('checks', 'workshop-graspnet-registration-v1', 'GraspNet tabletop depth alignment', ('scene', 'witness')),
            ('scores', 'workshop-measured-replay-v1', 'Measured-depth carry replay', ('scene', 'method')),
            ('pairs', 'workshop-graspnet-pair-gates-v1', 'Visual pair labels and local candidate gate', ('scene', 'target', 'move')),
        )
        for key, table, title, ids in row_specs:
            if records[key]:
                result = await qualia.table(table, title=title).write(
                    records[key], row_ids=[':'.join(str(r[i]) for i in ids) for r in records[key]])
                print(key, result['claim_id'], result['row_count'])


if __name__ == '__main__':
    asyncio.run(main())
