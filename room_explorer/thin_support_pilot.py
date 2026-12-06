"""Compare thin-support heuristics on the same visually labelled TUM desk crops.

Local scoring uses visible, nearby parent depth rather than the entire parent box's
highest points. The multi-view variant filters parent samples contradicted by clean
free-space rays, but does not track masks. TUM supplies measured depth and poses;
manual polygons and the two already inspected crops make this exploratory only.
"""
from __future__ import annotations
import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import carry_replay as replay
from . import contact_patch, contact_plane
from . import support_ray_pilot as rays


METHODS = ('original_box', 'levelled_box', 'local_single', 'local_multiview', 'labelled')


def capture_case(root, case, spec, views):
    raw = [(float(t), root / p) for t, p in (line.split() for line in (root/'depth.txt').read_text().splitlines()
           if line.strip() and not line.startswith('#'))]
    timestamp = case['rgb_timestamp']
    anchor = min(views, key=lambda f: abs(f[0]-timestamp))
    raw_match = min(raw, key=lambda f: abs(f[0]-timestamp))
    if anchor[1] != raw_match[1] or abs(anchor[0]-timestamp) > .025:
        raise ValueError('Missing aligned reference depth and pose')
    depths = rays.depth(anchor)
    size = spec['annotation_resolution']
    masks = {o['id']:replay.poly_mask(o['polygon'], depths.shape, size) for o in case['objects']}
    occupied = np.logical_or.reduce(list(masks.values()))
    top = replay.poly_mask(case['desk_outline'], depths.shape, size)
    xyz = replay.to_cloud(depths, top & ~occupied)
    # Desk is static, level in the motion-capture frame. Dominant 1 cm height band.
    world = xyz @ anchor[3].T + anchor[2]
    bins = np.floor(world[:,2] / .01).astype(int)
    ids, counts = np.unique(bins, return_counts=True)
    mode = ids[np.argmax(counts)]
    height = float(np.median(world[np.abs(bins-mode)<=1,2]))
    base = np.array([0.,0.,height])
    points = {}
    claimed = np.zeros(depths.shape, bool)
    for name in sorted(masks, key=lambda n:masks[n].sum()):
        obj = replay.to_cloud(depths, masks[name] & ~claimed)
        claimed |= masks[name]
        if len(obj)<20:
            raise ValueError(f'Insufficient depth on {name}')
        points[name] = obj @ anchor[3].T + anchor[2] - base
    desk_points = world - base
    desk_points = desk_points[abs(desk_points[:,2]) < .018]
    points['desk'] = desk_points
    # Preserve the annotated desk extent, but intersect its outline with the level plane.
    center = (base-anchor[2]) @ anchor[3]
    boxes = {n:np.percentile(p,[2,98],axis=0) for n,p in points.items()}
    boxes['desk'] = replay.desk_extent(case['desk_outline'], depths.shape, size, center, anchor[3])
    original, _, _ = replay.geometry(raw_match, case, size)
    neighbors = rays.chosen_views(views, anchor)
    if not neighbors:
        raise ValueError(f'Not enough separated verification views for {case["id"]}')
    verified = {}
    for name, p in points.items():
        removed = np.zeros(len(p), dtype=int)
        agrees = np.zeros(len(p), dtype=int)
        for frame in neighbors:
            residual, clean = rays.observe(p + base, frame)
            removed += clean & (residual > .025)
            agrees += clean & (abs(residual) <= .018)
        # No depth return through an occluder is not evidence against contact.
        verified[name] = p[(removed < 2) | (agrees > 0)]
    print(f'{case["id"]}: tabletop world z={height:.3f} m; '
          f'retained samples ' + ', '.join(f'{n} {len(verified[n])}/{len(p)}' for n,p in points.items()))
    return original, boxes, points, verified, base, neighbors


def local_graph(boxes, points, parent_points=None, *, verify_patch=None):
    parent_points = points if parent_points is None else parent_points
    parents = {'desk':None}
    diagnostics = []
    for child in sorted(set(boxes) - {'desk'}):
        lo, hi = boxes[child]
        base = np.percentile(points[child][:,2], 5)
        lower = points[child][points[child][:,2] <= np.percentile(points[child][:,2], 25)]
        query = np.percentile(lower[:,:2], [25,50,75], axis=0)
        candidates = []
        for parent, (a,b) in boxes.items():
            if parent == child or a[2] >= base:
                continue
            overlap = float(np.prod(np.maximum(0,np.minimum(hi[:2],b[:2])-np.maximum(lo[:2],a[:2]))) / np.prod(hi[:2]-lo[:2]))
            if parent == 'desk':
                gap, distance = base, 0.
            elif len(parent_points[parent]) >= 20:
                pp = parent_points[parent]
                nearest, ids = cKDTree(pp[:,:2]).query(query, k=20)
                gap = base - float(np.median(pp[ids,2]))
                distance = float(np.median(nearest))
            else:
                continue
            ok = overlap >= .30 and abs(gap) <= .025 and distance <= .045
            debug = dict(child=child, candidate=parent, gap_mm=round(gap*1000,2),
                         nearby_mm=round(distance*1000,2), overlap=round(overlap,3))
            if ok and verify_patch is not None:
                evidence = verify_patch(lower[:, :2], boxes[parent], base - gap)
                debug.update(evidence._asdict())
                ok = evidence.state != 'gap'
            diagnostics.append(dict(debug, eligible=bool(ok)))
            if ok:
                candidates.append((parent != 'desk', -abs(gap), overlap, parent))
        parents[child] = max(candidates)[-1] if candidates else None
    return parents, diagnostics


def run(root, annotations, *, include_contact_plane=False, verify_gaps=False):
    spec = json.loads(annotations.read_text())
    views = rays.inputs(root)
    rows, diagnostics = [], []
    for case in spec['cases']:
        name = case['id']
        original, level, points, verified, origin, neighbors = capture_case(root, case, spec, views)
        truth = {'desk':None, **{o['id']:o['parent'] for o in case['objects']}}
        graphs = [replay.infer(original), replay.infer(level), local_graph(level, points),
                  local_graph(level, points, verified), (truth, [])]
        named_graphs = list(zip(METHODS, graphs))
        if include_contact_plane:
            named_graphs.append(('contact_plane', contact_plane.graph(level, points)))
        if verify_gaps:
            assess = contact_patch.verifier(origin, neighbors)
            named_graphs.append(('local_gap_veto', local_graph(level, points, verify_patch=assess)))
        moved_parents = sorted(truth if verify_gaps else set(truth.values()) - {None})
        for method, (graph, debug) in named_graphs:
            diagnostics.extend(dict(d, case=name, method=method, eligible=bool(d['eligible']),
                                    label=d['candidate']==truth[d['child']]) for d in debug)
            print(method, graph)
            for parent in moved_parents:
                expected, actual = replay.carried(parent, truth), replay.carried(parent, graph)
                rows.append(dict(case=name, method=method, moved_parent=parent,
                                 expected=';'.join(sorted(expected)), actual=';'.join(sorted(actual)),
                                 correct=len(actual & expected), missed=len(expected-actual),
                                 unintended=len(actual-expected), exact=actual==expected))
    return rows, diagnostics


async def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('data', type=Path)
    ap.add_argument('annotations', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--no-capture', action='store_true')
    ap.add_argument('--contact-plane', action='store_true', help='Include a fitted local contact-plane comparator')
    ap.add_argument('--verify-gaps', action='store_true',
                    help='Check local candidate gaps across views and replay moves of every object')
    args = ap.parse_args()
    rows, diagnostics = run(args.data, args.annotations, include_contact_plane=args.contact_plane,
                            verify_gaps=args.verify_gaps)
    replay.save(args.output, rows)
    args.output.with_name(args.output.stem+'_edges.json').write_text(json.dumps(diagnostics, indent=2)+'\n')
    for method in dict.fromkeys(row['method'] for row in rows):
        subset = [r for r in rows if r['method']==method]
        print(method, {k:sum(r[k] for r in subset) for k in ('correct','missed','unintended','exact')})
    if not args.no_capture:
        import qualia
        name = 'tum-thin-support-contact-plane' if args.contact_plane else 'tum-thin-support-followup'
        if args.verify_gaps:
            name = 'tum-gap-replay-v1' if args.contact_plane else 'tum-gap-replay-no-plane-v1'
        table = qualia.table(name, title='Thin support replay comparisons', replace_own=True)
        rcpt = await table.write(rows, row_ids=[f'{r["case"]}:{r["method"]}:{r["moved_parent"]}' for r in rows])
        print({k:rcpt[k] for k in ('claim_id','row_count')})
        assessed = [edge for edge in diagnostics if 'state' in edge]
        if assessed:
            evidence = qualia.table('tum-gap-interface-diagnostics-v1', title='Assessed contact interfaces', replace_own=True)
            receipt = await evidence.write(assessed, row_ids=[f'{e["case"]}:{e["child"]}:{e["candidate"]}' for e in assessed])
            print({k:receipt[k] for k in ('claim_id','row_count')})


if __name__ == '__main__':
    asyncio.run(main())
