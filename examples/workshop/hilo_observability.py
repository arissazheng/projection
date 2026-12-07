"""Evaluate held-out depth rays against separately scanned, posed HILO meshes.

Only object meshes are rendered. Labels measure distance from the released model
surface, not contact or carry. Mesh geometry was separately scanned; fitted pose
annotations need not be independent of the recorded RGB-D.
"""
import argparse
import asyncio
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

from depth_observability import OFFSETS_MM, TOL, scores, write_csv
from hilo_extract import ELEVATION, SCENES
from room_explorer.support_ray_pilot import observe

# The entire 7-elevation ring is used, other than the fitting origin (arc 0)
# as an evaluation anchor. Witness sets surround each anchor at ±45°/±90°.
ANCHORS = (2, 4, 6)
NORMALIZED_POLICIES = ('fixed_two', 'half_budget', 'all_views')


def read_json(path):
    return json.loads(path.read_text())


def transform_m(matrix):
    t = np.array(matrix, dtype=float)
    np.testing.assert_allclose(t[3], [0, 0, 0, 1], atol=1e-5)
    np.testing.assert_allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=.001)
    assert np.linalg.det(t[:3, :3]) > .999
    t[:3, 3] /= 1000.
    return t


def read_scene(root, scene):
    folder = root / 'HILO_Scenes' / scene
    pose_data = read_json(folder / 'camera_poses.json')
    annotations = read_json(folder / 'object_pose_wrt_arc0_image7.json')
    calib = [read_json(next((root / 'HILO_Scenes').glob(f'*params_arc{suffix}.json'))) for suffix in ('0123', '4567')]
    meshes = []
    for obj in annotations:
        path = root / 'HILO_Objects' / 'simplified' / f'{obj["Model"]}_simplified.obj'
        mesh = trimesh.load_mesh(path, process=False)
        mesh.apply_scale(.001)
        assert .01 < max(mesh.extents) < 1.5, (path.name, mesh.extents)
        mesh.apply_transform(transform_m(obj['trans']))
        meshes.append(mesh)
    scene_mesh = trimesh.util.concatenate(meshes)
    views = []
    for arc in range(8):
        key = f'arc{arc}_image{ELEVATION}'
        pose = transform_m(pose_data[key])
        k = np.asarray(calib[arc // 4]['depth_K'])
        d = np.asarray(Image.open(folder / 'depth_undistorted' / f'{key}.png'), dtype=float) / 1000
        assert d.shape == (576, 640) and .2 < np.median(d[d > 0]) < 4
        views.append(((arc, None, pose[:3, 3], pose[:3, :3]), d, (k[0, 0], k[1, 1], k[0, 2], k[1, 2])))
    return RayMeshIntersector(scene_mesh), views


def render_depth(mesh, view):
    frame, measured, k = view
    fx, fy, cx, cy = k
    yy, xx = np.indices(measured.shape)
    dirs = np.column_stack(((xx.ravel()-cx)/fx, (yy.ravel()-cy)/fy, np.ones(xx.size)))
    loc, ray, _ = mesh.intersects_location(np.broadcast_to(frame[2], dirs.shape).copy(),
                                           dirs @ frame[3].T, multiple_hits=False)
    camera_z = (loc - frame[2]) @ frame[3][:, 2]
    depth = np.zeros(xx.size)
    depth[ray] = camera_z
    return depth.reshape(measured.shape)


def make_queries(render, measured, pose, k):
    fx, fy, cx, cy = k
    v, u = np.mgrid[12:render.shape[0]-12:4, 12:render.shape[1]-12:4]
    valid = (render[v, u] >= .25) & (render[v, u] <= 2.5)
    v, u = v[valid], u[valid]
    stencil = np.stack([render[v+dy, u+dx] for dy in (-2, 0, 2) for dx in (-2, 0, 2)])
    edge = (stencil.min(axis=0) == 0) | (np.ptp(stencil, axis=0) >= .035)
    z = render[v, u]
    residual = measured[v, u] - z
    checked = (measured[v, u] > 0) & (np.abs(residual) <= .030)
    rays = np.column_stack(((u-cx)/fx, (v-cy)/fy, np.ones(z.size)))
    points = np.vstack([(rays * (z - offset/1000)[:, None]) @ pose[3].T + pose[2] for offset in OFFSETS_MM])
    return points, edge, checked, residual


def policies(residual, clean):
    free = (clean & (residual > TOL)).sum(axis=0)
    conflict = (clean & (np.abs(residual) <= TOL)).any(axis=0)
    return dict(fixed_two=(free >= 2) & ~conflict,
                half_budget=(free >= (len(residual) + 1)//2) & ~conflict,
                all_views=(free == len(residual)) & ~conflict)


def counts(scene, arc, residual, clean, edge, checked):
    rows = []
    for offset_i, offset in enumerate(OFFSETS_MM):
        r, c = residual[:, offset_i], clean[:, offset_i]
        pairs = [tuple(range(4)), (0, 1), *[p for p in combinations(range(4), 2) if p != (0, 1)]]
        for selected in pairs:
            ids = list(selected)
            votes = policies(r[ids], c[ids])
            fusion = scores(r[ids], c[ids])['mean_tsdf']
            np.testing.assert_array_equal(votes['fixed_two'], scores(r[ids], c[ids])['two_clean_no_hit'] > TOL)
            votes['mean_projective'] = fusion > TOL
            if len(ids) == 4:
                first_two = policies(r[:2], c[:2])['fixed_two']
                votes['new_free_vs_nearest_pair'] = votes['fixed_two'] & ~first_two
                votes['lost_free_vs_nearest_pair'] = first_two & ~votes['fixed_two']
                votes['free_in_both_budgets'] = first_two & votes['fixed_two']
            for region, region_mask in [('mesh_boundary', edge), ('mesh_interior', ~edge)]:
                for ref, mask in [('mesh', region_mask), ('anchor_checked', region_mask & checked)]:
                    for method, flag in votes.items():
                        rows.append(dict(scene=scene, anchor_arc=arc, views=len(ids), subset=','.join(map(str, ids)),
                                         region=region, reference=ref, method=method, offset_mm=offset,
                                         queries=int(mask.sum()), free=int((flag & mask).sum())))
    return rows


def evaluate(root, scene):
    mesh, views = read_scene(root, scene)
    rows, audit = [], []
    for arc in tqdm(ANCHORS, desc=scene):
        anchor = views[arc]
        d_mesh = render_depth(mesh, anchor)
        q, edge, checked, discrepancy = make_queries(d_mesh, anchor[1], anchor[0], anchor[2])
        core = ~edge
        med = float(np.median(np.abs(discrepancy[core]))) if core.any() else np.nan
        agree = float(checked[core].mean()) if core.any() else 0.
        # Qualify via anchor sensor only. Do not adjust mesh against witnesses.
        keep = bool(core.sum() >= 100 and med <= .020 and agree >= .65)
        audit.append(dict(scene=scene, anchor_arc=arc, mesh_queries=len(edge), boundary=int(edge.sum()),
                          boundary_checked=int((edge & checked).sum()), interior_checked=int((core & checked).sum()),
                          interior_median_abs_mm=med * 1000, accepted=keep))
        if not keep:
            continue
        others = [(arc + shift) % 8 for shift in (1, -1, 2, -2)]
        witness_samples = [observe(q, views[j][0], depth_image=views[j][1], intrinsics=views[j][2]) for j in others]
        residual, clean = map(np.stack, zip(*witness_samples))
        shape = (4, len(OFFSETS_MM), len(edge))
        rows.extend(counts(scene, arc, residual.reshape(shape), clean.reshape(shape), edge, checked))
    return rows, audit


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--scenes', nargs='+', choices=SCENES, default=SCENES)
    p.add_argument('--capture', action='store_true')
    args = p.parse_args()
    rows, audit = [], []
    for scene in args.scenes:
        r, a = evaluate(args.root, scene)
        rows.extend(r)
        audit.extend(a)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / 'mesh_audit.csv', audit)
    if rows:
        write_csv(args.out / 'probe_counts.csv', rows)
    print(*audit, sep='\n')
    if args.capture:
        import qualia
        ids = ['scene', 'anchor_arc', 'subset', 'region', 'reference', 'method', 'offset_mm']
        if rows:
            receipt = await qualia.table('workshop-hilo-scan-probes-v1', title='Fitted object-scan ray evidence').write(
                rows, row_ids=[':'.join(str(r[k]) for k in ids) for r in rows])
            print('probes', receipt['claim_id'], receipt['row_count'])
        receipt = await qualia.table('workshop-hilo-alignment-v1', title='Fitted object-scan alignment checks').write(
            audit, row_ids=[f'{r["scene"]}:{r["anchor_arc"]}' for r in audit])
        print('audit', receipt['claim_id'], receipt['row_count'])


if __name__ == '__main__':
    asyncio.run(main())
