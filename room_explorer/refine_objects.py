"""Clean up and fill in segmented objects.

Segmentation assigns splats to an object by voting across views, which leaves two kinds of
error: stray clusters that are not part of the object, and holes where some of the object's
own splats stayed in the background. This tool fixes both, per object:

1. Clean: split the object into connected clusters (splats closer than a few times their
   typical spacing are connected) and send small clusters away from the main body back to
   the background.
2. Fill: take background splats that sit inside the object's footprint (seen from above),
   above the surface it stands on and no higher than its top, and that connect to the object
   through a chain of nearby splats. Move them from the background into the object.

    python -m room_explorer.refine_objects examples/andys_kitchen_interactive/objects

It rewrites each object PLY and scene_without_objects.ply in place, keeping the originals as
*.orig.ply on the first run, and adds a "refined" entry to each object in objects.json. Run
room_explorer.fill_holes afterwards to rebuild the patched background.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, cKDTree

from .ply import read_ply, write_ply
from .scene_format import OBJECT_BACKGROUND

# PLY axes from training: y is vertical and points down, so a smaller y is higher up.
VERTICAL = 1
GROUND = (0, 2)


def positions(rows: np.ndarray) -> np.ndarray:
    return np.stack([rows['x'], rows['y'], rows['z']], axis=1).astype(np.float64)


def components(points: np.ndarray, radius: float) -> np.ndarray:
    """Label the clusters of points connected by steps shorter than radius."""
    pairs = cKDTree(points).query_pairs(radius, output_type='ndarray')
    n = len(points)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def keep_main_body(points: np.ndarray, radius: float, min_share: float) -> np.ndarray:
    """Mask of the points in clusters at least min_share the size of the largest one."""
    labels = components(points, radius)
    sizes = np.bincount(labels)
    return sizes[labels] >= max(min_share * sizes.max(), 20)


def support_plane(ring: np.ndarray, bottom: float, band: float):
    """Fit the surface under the object as y = a*x + b*z + c from the splats around it."""
    near = ring[np.abs(ring[:, VERTICAL] - bottom) < band]
    if len(near) < 30:
        return lambda xz: np.full(len(xz), bottom)
    A = np.c_[near[:, GROUND], np.ones(len(near))]
    y = near[:, VERTICAL]
    keep = np.ones(len(near), bool)
    for _ in range(5):  # trim splats off the plane, such as a backsplash or other objects
        coef, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        residual = np.abs(A @ coef - y)
        keep = residual < max(np.percentile(residual, 60), 0.004)
    return lambda xz: np.c_[xz, np.ones(len(xz))] @ coef


def refine(obj: np.ndarray, background: np.ndarray, *, spacing_factor: float, min_share: float,
           margin: float, clearance: float, gap: float):
    """Return (object mask to keep, background indices to move into the object, report)."""
    points = positions(obj)
    spacing = float(np.median(cKDTree(points).query(points, k=2)[0][:, 1]))
    radius = max(spacing * spacing_factor, 0.006)
    # Clusters only count as strays when a clear gap separates them from the body.
    keep = keep_main_body(points, max(radius, gap), min_share)
    body = points[keep]

    # The footprint from above, grown by a margin, and the height range the object fills.
    ground = body[:, GROUND]
    center = ground.mean(axis=0)
    grown = Delaunay(np.concatenate([ground + offset for offset in
                                     margin * np.array([[1, 0], [-1, 0], [0, 1], [0, -1],
                                                        [.7, .7], [.7, -.7], [-.7, .7], [-.7, -.7]])]))
    top = np.percentile(body[:, VERTICAL], 1) - margin
    bottom = np.percentile(body[:, VERTICAL], 99)

    bg = positions(background)
    window = np.all(np.abs(bg[:, GROUND] - center) < np.ptp(ground, axis=0) / 2 + 3 * margin, axis=1)
    window_index = np.flatnonzero(window)
    local = bg[window_index]
    surface = support_plane(local[grown.find_simplex(local[:, GROUND]) < 0], bottom, 0.05)

    inside = grown.find_simplex(local[:, GROUND]) >= 0
    above = local[:, VERTICAL] < surface(local[:, GROUND]) - clearance
    below_top = local[:, VERTICAL] > top
    candidates = window_index[inside & above & below_top]

    # Grow from the object through chains of nearby splats so loose background inside the
    # footprint (a wall behind it, a floater) is not swallowed.
    added = np.zeros(len(candidates), bool)
    if len(candidates):
        cand_points = bg[candidates]
        frontier = body
        for _ in range(30):
            dist, _ = cKDTree(frontier).query(cand_points, distance_upper_bound=radius)
            new = (dist < radius) & ~added
            if not new.any():
                break
            added |= new
            frontier = cand_points[new]
    moved = candidates[added]
    report = {
        'kept': int(keep.sum()), 'dropped_strays': int((~keep).sum()), 'filled': int(len(moved)),
        'radius': round(radius, 4), 'inside_footprint': int(len(candidates)),
    }
    return keep, moved, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('objects', type=Path, help='object folder with objects.json and the background PLY')
    ap.add_argument('--spacing-factor', type=float, default=3.0,
                    help='connect splats closer than this many typical spacings')
    ap.add_argument('--min-share', type=float, default=0.1,
                    help='keep clusters at least this share of the largest one')
    ap.add_argument('--gap', type=float, default=0.025,
                    help='a cluster this far from the body (scene units) counts as a stray')
    ap.add_argument('--margin', type=float, default=0.01, help='footprint and top margin, in scene units')
    ap.add_argument('--clearance', type=float, default=0.008,
                    help='leave splats this close to the support surface in the background')
    args = ap.parse_args()

    folder = args.objects
    meta_path = folder / 'objects.json'
    meta = json.loads(meta_path.read_text())
    background_path = folder / OBJECT_BACKGROUND
    for path in [background_path] + [folder / o['ply'] for o in meta['objects']]:
        original = path.with_suffix('.orig.ply')
        if not original.exists():
            shutil.copy2(path, original)

    background = read_ply(background_path.with_suffix('.orig.ply'))
    taken = np.zeros(len(background), bool)
    returned = []
    for entry in meta['objects']:
        path = folder / entry['ply']
        obj = read_ply(path.with_suffix('.orig.ply'))
        available = np.flatnonzero(~taken)
        keep, moved, report = refine(obj, background[available], spacing_factor=args.spacing_factor,
                                     min_share=args.min_share, margin=args.margin, clearance=args.clearance,
                                     gap=args.gap)
        moved = available[moved]
        taken[moved] = True
        rows = np.concatenate([obj[keep], background[moved]])
        returned.append(obj[~keep])
        write_ply(path, rows)
        pts = positions(rows)
        entry['center'] = [round(float(v), 4) for v in np.median(pts, axis=0)]
        entry['splats'] = int(len(rows))
        entry['refined'] = report
        print(f"{entry['label']}: kept {report['kept']}, dropped {report['dropped_strays']} strays, "
              f"filled {report['filled']} -> {len(rows)} splats")

    write_ply(background_path, np.concatenate([background[~taken], *returned]))
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f'Background: {len(background)} -> {int((~taken).sum()) + sum(map(len, returned))} splats')


if __name__ == '__main__':
    main()
