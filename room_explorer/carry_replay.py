"""Replay parent translations on two visually annotated TUM RGB-D desk views.

From measured depth and hand masks, adapt the repo's AABB height-gap/overlap
heuristic to metres. Evaluate only declared visible objects. The parent labels
are consumed by the reference/scorer, never by the geometry heuristic. Methods
share the same root translation; drop destination and collisions are outside scope.
"""
from __future__ import annotations
import argparse
import asyncio
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .support_ray_pilot import FX, FY, CX, CY

GAP_M = .02
MIN_OVERLAP = .30


def poly_mask(poly, shape, annotation_size):
    h, w = shape
    sx, sy = w / annotation_size[0], h / annotation_size[1]
    im = Image.new('1', (w, h))
    ImageDraw.Draw(im).polygon([(round(x*sx), round(y*sy)) for x, y in poly], fill=1)
    return np.asarray(im, dtype=bool)


def to_cloud(depth, mask):
    y, x = np.where(mask & (depth > .35) & (depth < 4))
    z = depth[y, x]
    return np.column_stack(((x-CX)*z/FX, (y-CY)*z/FY, z))


def fit_table(cloud):
    rng = np.random.default_rng(3)
    if len(cloud) < 30:
        raise ValueError('Too little valid desktop depth')
    best = np.zeros(len(cloud), dtype=bool)
    for idx in rng.integers(0, len(cloud), size=(120, 3)):
        a,b,c = cloud[idx]
        n = np.cross(b-a,c-a)
        mag = np.linalg.norm(n)
        if mag < 1e-9:
            continue
        inliers = abs((cloud-a) @ (n/mag)) < .009
        if inliers.sum() > best.sum():
            best = inliers
    center = cloud[best].mean(0)
    _, _, basis = np.linalg.svd(cloud[best]-center, full_matrices=False)
    if basis[2] @ center > 0:
        basis[2] *= -1
    return center, basis, float(best.mean())


def desk_extent(outline, shape, annotation_size, center, basis):
    sx, sy = shape[1] / annotation_size[0], shape[0] / annotation_size[1]
    xy = np.asarray(outline, float)*[sx,sy]
    rays = np.column_stack(((xy[:,0]-CX)/FX, (xy[:,1]-CY)/FY, np.ones(len(xy))))
    depth = (center @ basis[2]) / (rays @ basis[2])
    xy_local = ((rays*depth[:,None]-center) @ basis.T)[:,:2]
    return np.r_[xy_local.min(0), -.12], np.r_[xy_local.max(0), 0.]


def geometry(frame, case, size):
    ts, path = frame
    depth = np.asarray(Image.open(path), dtype=float) / 5000
    shape = depth.shape
    masks = {o['id']: poly_mask(o['polygon'], shape, size) for o in case['objects']}
    center, basis, quality = fit_table(to_cloud(depth, poly_mask(case['clear_desk'], shape, size)))
    boxes = {'desk': desk_extent(case['desk_outline'], shape, size, center, basis)}
    counts = {}
    assigned = np.zeros(shape, bool)
    for name in sorted(masks, key=lambda k: masks[k].sum()):
        cloud = to_cloud(depth, masks[name] & ~assigned)
        assigned |= masks[name]
        if len(cloud) < 20:
            raise ValueError(f'Insufficient depth for {case["id"]}/{name}: {len(cloud)}')
        counts[name] = len(cloud)
        boxes[name] = np.percentile((cloud-center) @ basis.T, [2,98], axis=0)
    return boxes, counts, quality


def infer(boxes):
    parents = {'desk': None}
    diagnostics = []
    for name, (lo,hi) in boxes.items():
        if name == 'desk':
            continue
        candidates = []
        for parent, (a,b) in boxes.items():
            if parent == name:
                continue
            gap = float(lo[2] - b[2])
            overlap = float(np.prod(np.maximum(0,np.minimum(hi[:2],b[:2])-np.maximum(lo[:2],a[:2]))) / np.prod(hi[:2]-lo[:2]))
            eligible = abs(gap) < GAP_M and overlap >= MIN_OVERLAP and a[2] < lo[2]
            diagnostics.append(dict(child=name, candidate=parent, gap_mm=gap*1000, overlap=overlap, eligible=eligible))
            if eligible:
                # Same object-first ordering as the repo, then footprint overlap.
                candidates.append((parent != 'desk', overlap, -abs(gap), parent))
        parents[name] = max(candidates)[-1] if candidates else None
    return parents, diagnostics


def carried(root, parents):
    found = {root}
    while True:
        expanded = found | {child for child, parent in parents.items() if parent in found}
        if expanded == found:
            return found - {root}
        found = expanded


def evaluate(root, annotations):
    spec = json.loads(annotations.read_text())
    lines = (root / 'depth.txt').read_text().splitlines()
    frames = [(float(t), root / f) for t,f in [line.split() for line in lines if line.strip() and not line.startswith('#')]]
    rows, edges = [], []
    for case in spec['cases']:
        truth = {'desk':None, **{o['id']:o['parent'] for o in case['objects']}}
        frame = min(frames, key=lambda fr: abs(fr[0]-case['rgb_timestamp']))
        delta_ms = abs(frame[0]-case['rgb_timestamp'])*1000
        if delta_ms > 25:
            raise ValueError(f'Poor RGB/depth alignment for {case["id"]}')
        boxes, counts, quality = geometry(frame, case, spec['annotation_resolution'])
        predicted, diagnostics = infer(boxes)
        print(case['id'], f'frame difference {delta_ms:.1f} ms; desk inliers {quality:.1%}', counts)
        print('geometry-only parents:', predicted)
        print('visible-reference parents:', truth)
        edges.extend(dict(case=case['id'], **e, label=e['candidate']==truth[e['child']], chosen=predicted[e['child']]==e['candidate']) for e in diagnostics)
        for parent in sorted(set(truth.values()) - {None}):
            expected = carried(parent, truth)
            for method, graph in [('snap_only',{}),('inferred_supports',predicted),('labelled_supports',truth)]:
                actual = carried(parent, graph)
                rows.append(dict(case=case['id'], moved_parent=parent, method=method, expected=';'.join(sorted(expected)),
                                 actual=';'.join(sorted(actual)), correct=len(expected & actual), missed=len(expected-actual),
                                 unintended=len(actual-expected), exact=actual==expected))
    return rows, edges


def save(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


async def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('data', type=Path)
    ap.add_argument('annotations', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--no-capture', action='store_true')
    args = ap.parse_args()
    rows, edges = evaluate(args.data, args.annotations)
    save(args.out, rows)
    save(args.out.with_name(args.out.stem + '_edges.csv'), edges)
    for method in ('snap_only','inferred_supports','labelled_supports'):
        r = [x for x in rows if x['method']==method]
        print(method, {k:sum(x[k] for x in r) for k in ('correct','missed','unintended','exact')}, 'moves', len(r))
    if not args.no_capture:
        import qualia
        table = qualia.table('tum-desk-carry-replay', title='Scripted carries on TUM RGB-D desk crops', replace_own=True)
        receipt = await table.write(rows, row_ids=[f'{r["case"]}:{r["moved_parent"]}:{r["method"]}' for r in rows])
        print({k:receipt[k] for k in ('claim_id','row_count')})


if __name__ == '__main__':
    asyncio.run(main())
