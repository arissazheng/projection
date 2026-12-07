"""Replay the visually labeled UW tabletop control from the original scene archives."""
from __future__ import annotations

import argparse
import asyncio
import json
import tarfile
from itertools import combinations
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from . import carry_replay as replay
from . import contact_patch, contact_plane, support_ray_pilot as rays
from .thin_support_pilot import local_graph

# UW depthToCloud.m uses 1-based pixel indices and a 320, 240 center.
INTRINSICS = (570.3, 570.3, 319., 239.)


def read_views(raw_path, pose_path, scene, frame_numbers):
    with tarfile.open(pose_path) as archive:
        member = next(m for m in archive if PurePosixPath(m.name).name == f'{scene}.pose')
        with archive.extractfile(member) as stream:
            poses = np.array([[float(v) for v in row.split(':')[1].split()]
                              for row in stream.read().decode().splitlines() if ':' in row])
    # UW's MATLAB example conjugates the scalar-first quaternion before the
    # passive quatrotate. SciPy uses active rotations, so use the original q.
    rotation = Rotation.from_quat(poses[:, [1, 2, 3, 0]]).as_matrix()
    with tarfile.open(raw_path) as archive:
        depth_members = {int(m.name.rsplit('_', 2)[-2]): m for m in archive
                         if m.isfile() and PurePosixPath(m.name).name.startswith(scene + '_')
                         and m.name.endswith('_depth.png')}
        if sorted(depth_members) != list(range(1, len(poses) + 1)):
            raise ValueError('Pose rows do not match the contiguous one-based depth sequence')
        views = []
        for frame in frame_numbers:
            with archive.extractfile(depth_members[frame]) as stream, Image.open(stream) as png:
                depth = np.asarray(png, dtype=float) / 1000.
            views.append((frame, depth, poses[frame - 1, 4:], rotation[frame - 1]))
    return views


def world_cloud(view, mask):
    frame, depth, position, rotation = view
    fx, fy, cx, cy = INTRINSICS
    y, x = np.nonzero(mask & (depth > .35) & (depth < 4.))
    z = depth[y, x]
    xyz = np.column_stack(((x-cx)*z/fx, (y-cy)*z/fy, z))
    return xyz @ rotation.T + position


def table_basis(points, camera_position):
    origin = np.median(points, axis=0)
    normal = np.linalg.svd(points - origin, full_matrices=False)[2][-1]
    if normal @ (camera_position - origin) < 0:
        normal = -normal
    axis_x = np.array([1., 0., 0.]) - normal[0] * normal
    axis_x /= np.linalg.norm(axis_x)
    return origin, np.column_stack([axis_x, np.cross(normal, axis_x), normal])


def alignment_checks(reference, witnesses, patch_world):
    if len(witnesses) < 2 or any(np.linalg.norm(a[2]-b[2]) < .035
                                for a, b in combinations([reference, *witnesses], 2)):
        raise ValueError('Require two separated witnesses and a separate reference camera')
    checks = []
    for number, depth, position, rotation in witnesses:
        residual, clean = rays.observe(patch_world, (number, depth, position, rotation),
                                       depth_image=depth, intrinsics=INTRINSICS)
        errors = np.abs(residual[clean])
        within = float((np.abs(residual[clean]) <= .030).sum() / len(residual))
        checks.append(dict(witness=number, baseline_m=float(np.linalg.norm(position-reference[2])),
                           clean_fraction=float(clean.mean()), within_30mm_fraction=within,
                           median_error_mm=float(np.median(errors)*1000) if len(errors) else None,
                           passed=bool(len(errors) and within >= .50 and np.median(errors) <= .015)))
    return checks


def prepare(spec, reference, witnesses, patch_world):
    origin, basis = table_basis(patch_world, reference[2])
    mask = lambda poly: replay.poly_mask(poly, reference[1].shape, spec['annotation_resolution'])
    object_masks = {o['id']:mask(o['polygon']) for o in spec['objects']}
    points = {name:(world_cloud(reference, region)-origin) @ basis for name, region in object_masks.items()}
    table = (world_cloud(reference, mask(spec['desk_extent_polygon']) &
                         ~np.logical_or.reduce(list(object_masks.values()))) - origin) @ basis
    points['desk'] = table[np.abs(table[:, 2]) <= .018]
    if min(map(len, points.values())) < 20:
        raise ValueError('Insufficient observed depth on one annotated object or desk')
    boxes = {name:np.percentile(p, [2, 98], axis=0) for name, p in points.items()}
    levelled_views = [(n, d, (p-origin) @ basis, basis.T @ r) for n, d, p, r in witnesses]
    return points, boxes, levelled_views


def score(spec, points, boxes, views):
    truth = {'desk':None, **{o['id']:o['parent'] for o in spec['objects']}}
    check = contact_patch.verifier(np.zeros(3), views, depth_loader=lambda view:view[1], intrinsics=INTRINSICS)
    methods = {'levelled_box':replay.infer(boxes), 'local_single':local_graph(boxes, points),
               'contact_plane':contact_plane.graph(boxes, points),
               'local_gap_veto':local_graph(boxes, points, verify_patch=check)}
    rows, edges = [], []
    for method, (graph, debug) in methods.items():
        print(method, graph)
        edges.extend(dict(entry, method=method, eligible=bool(entry['eligible']),
                          label=entry['candidate']==truth[entry['child']]) for entry in debug)
        for parent in sorted(truth):
            expected, actual = replay.carried(parent, truth), replay.carried(parent, graph)
            rows.append(dict(case=spec['scene'], method=method, moved_parent=parent,
                             expected=';'.join(sorted(expected)), actual=';'.join(sorted(actual)),
                             correct=len(actual & expected), missed=len(expected-actual),
                             unintended=len(actual-expected), exact=actual==expected))
    return rows, edges


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw_archive', type=Path)
    parser.add_argument('pose_archive', type=Path)
    parser.add_argument('annotation', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    spec = json.loads(args.annotation.read_text())
    reference, *witnesses = read_views(args.raw_archive, args.pose_archive, spec['scene'],
                                      [spec['reference'], *spec['witnesses']])
    patch = world_cloud(reference, replay.poly_mask(spec['desk_plane_patch'], reference[1].shape,
                                                    spec['annotation_resolution']))[::12]
    checks = alignment_checks(reference, witnesses, patch)
    print(json.dumps(checks, indent=2))
    if args.capture:
        import qualia
        receipt = await qualia.table('uw-tabletop-registration-v2', title='UW tabletop registration check', replace_own=True).write(
            checks, row_ids=[str(c['witness']) for c in checks])
        print(receipt['claim_id'])
    if not all(c['passed'] for c in checks):
        raise SystemExit('Held-out desk alignment failed; no carry scores reported')
    rows, edges = score(spec, *prepare(spec, reference, witnesses, patch))
    replay.save(args.output, rows)
    args.output.with_name(args.output.stem + '_edges.json').write_text(json.dumps(edges, indent=2)+'\n')
    if args.capture:
        receipt = await qualia.table('uw-tabletop-holdout-control-v1', title='UW tabletop carry replay').write(
            rows, row_ids=[f'{r["case"]}:{r["method"]}:{r["moved_parent"]}' for r in rows])
        print(receipt['claim_id'])
        assessed = [edge for edge in edges if 'state' in edge]
        if assessed:
            receipt = await qualia.table('uw-tabletop-interface-evidence-v1', title='UW assessed contact interfaces').write(
                assessed, row_ids=[f'{e["child"]}:{e["candidate"]}' for e in assessed])
            print(receipt['claim_id'])


if __name__ == '__main__':
    asyncio.run(main())
