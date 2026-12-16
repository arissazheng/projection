"""A fitted local support-surface baseline for gravity-aligned metric point clouds."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def fit_height_plane(points, origin):
    """Fit z(x,y) with residual clipping; reject cliff faces and unstable fits."""
    xy = points[:, :2] - origin
    design = np.column_stack((xy, np.ones(len(points))))
    z = points[:, 2]
    keep = np.ones(len(points), dtype=bool)
    for _ in range(3):
        if keep.sum() < max(12, len(points) // 2):
            return None
        spread = np.linalg.svd(xy[keep] - xy[keep].mean(axis=0), compute_uv=False)
        if spread[-1] / np.sqrt(keep.sum()) < .002:
            return None
        plane, _, _, _ = np.linalg.lstsq(design[keep], z[keep], rcond=None)
        errors = z - design @ plane
        median = np.median(errors[keep])
        mad = np.median(abs(errors[keep] - median))
        keep &= abs(errors - median) <= max(.004, 3 * 1.4826 * mad)
    if keep.sum() < max(12, len(points) // 2):
        return None
    if np.linalg.norm(plane[:2]) > np.tan(np.deg2rad(20)) or np.median(abs(errors[keep])) > .008:
        return None
    return plane


def graph(boxes, points):
    """Rank plausible parents by the fitted patch gap, with no object-type prior."""
    trees = {name: cKDTree(p[:, :2]) for name, p in points.items() if len(p) >= 20}
    parents = {'desk': None}
    diagnostics = []
    for child in sorted(set(boxes) - {'desk'}):
        lo, hi = boxes[child]
        footprint = np.prod(hi[:2] - lo[:2])
        base, cutoff = np.percentile(points[child][:, 2], [5, 25])
        lower_xy = points[child][points[child][:, 2] <= cutoff, :2]
        queries = np.percentile(lower_xy, [25, 50, 75], axis=0)
        center = queries[1]
        candidates = []
        for parent, (a, b) in boxes.items():
            if parent == child or parent not in trees or a[2] >= base or footprint <= 0:
                continue
            overlap = float(np.prod(np.maximum(0, np.minimum(hi[:2], b[:2]) -
                                               np.maximum(lo[:2], a[:2]))) / footprint)
            distances, indices = trees[parent].query(queries, k=min(40, len(points[parent])))
            near = distances <= .045
            if not near.all(axis=1).any():
                continue
            patch = points[parent][np.unique(indices[near])]
            if len(patch) < 20:
                continue
            plane = fit_height_plane(patch, center)
            if plane is None:
                continue
            gap = base - float(plane[2])
            distance = float(np.median(distances[:, 0]))
            eligible = overlap >= .30 and abs(gap) <= .025 and distance <= .045
            diagnostics.append(dict(child=child, candidate=parent, gap_mm=round(gap*1000, 2),
                                    nearby_mm=round(distance*1000, 2), overlap=round(overlap, 3),
                                    eligible=bool(eligible)))
            if eligible:
                candidates.append((-abs(gap), overlap, parent))
        parents[child] = max(candidates)[-1] if candidates else None
    return parents, diagnostics
