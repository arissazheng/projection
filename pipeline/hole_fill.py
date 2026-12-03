"""Fill the hole an object leaves in a Gaussian-splat room when it is removed or moved.

    python -m pipeline.hole_fill BACKGROUND.ply OBJECT.ply OUT.ply

BACKGROUND.ply is the room with the object's splats removed (for example
scene_without_objects.ply from colab/segment_objects.py), OBJECT.ply the object's splats.
OUT.ply is the background with the hole patched. It contains every splat property, so
any viewer that reads the original scene reads it too.

Approach ("patch fill", the 3D counterpart of the single-photo background extension):

1. Footprint: project the object's splats onto the horizontal plane and grow the outline
   a little. That is the area that may never have been seen.
2. Support surface: fit a plane (RANSAC) to the background splats in a ring around the
   footprint, near the object's base: the floor or tabletop it stood on.
3. Holes: cells of the footprint where the background has little opaque surface on that
   plane, because the object hid it in every frame.
4. Patch: one flat, opaque splat per hole cell, lying in the plane, coloured by
   inverse-distance blending of the surrounding surface splats' colours.
5. Ghosts: semi-transparent background splats left inside the footprint above the
   surface (pieces of the object the segmentation missed) are removed.

Works for objects that rest on a flat surface. Holes in walls or complex backgrounds
need inpainting (see the object-editing notes in the README).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

UP = np.array([0.0, -1.0, 0.0])  # the pipeline's PLY files store +y pointing down
CELL = 0.12  # patch grid spacing, scene units
MARGIN = 0.35  # grow the footprint by this much: object edges cast the widest gaps
RING = 1.2  # width of the band around the footprint used to fit and colour the surface
PLANE_TOL = 0.15  # splats this close to the plane count as on the surface
SUPPORT_RANGE = (-1.5, 0.6)  # search heights around the object's base for the surface
GHOST_OPACITY = 0.5  # leftover splats more transparent than this are removed
KNN = 48  # surface splats whose trimmed-mean colour fills each patch cell
TRIM = 0.25  # drop this share of the brightest and of the darkest neighbours
VIEW_BAND = (0.5, 1.0)  # look this far below / above the fitted layer for the visible surface
FLAT_ALIGN = 0.8  # a splat lies on the surface if its thin axis is this close to the normal
HOLE_COVERAGE = 0.35  # a cell is a hole below this share of the ring's typical coverage
FEATHER = 2  # patch cells this close to real surface fade in (opacity ramp)


def read_ply(path: Path) -> np.ndarray:
    data = path.read_bytes()
    end = data.index(b'end_header\n') + len(b'end_header\n')
    lines = data[:end].decode('ascii').splitlines()
    if 'format binary_little_endian 1.0' not in lines:
        raise ValueError(f'{path.name}: only binary little-endian PLY is supported')
    names = [l.split()[2] for l in lines if l.startswith('property float')]
    count = int(next(l for l in lines if l.startswith('element vertex')).split()[2])
    return np.frombuffer(data, dtype=np.dtype([(n, '<f4') for n in names]), count=count, offset=end).copy()


def write_ply(path: Path, rows: np.ndarray, comment: str = 'Patched by pipeline/hole_fill.py') -> None:
    header = ['ply', 'format binary_little_endian 1.0', f'comment {comment}', f'element vertex {len(rows)}']
    header += [f'property float {n}' for n in rows.dtype.names] + ['end_header']
    path.write_bytes(('\n'.join(header) + '\n').encode('ascii') + np.ascontiguousarray(rows).tobytes())


def positions(rows: np.ndarray) -> np.ndarray:
    return np.stack([rows['x'], rows['y'], rows['z']], 1).astype(np.float64)


def opacity(rows: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-rows['opacity'].astype(np.float64)))


def thin_axis(rows: np.ndarray) -> np.ndarray:
    """Unit direction of each splat's thinnest axis: its surface normal if it is flat."""
    q = np.stack([rows['rot_0'], rows['rot_1'], rows['rot_2'], rows['rot_3']], 1).astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    rot = np.stack([  # rotation matrices, rows of R
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1),
    ], 1)
    axis = np.argmin(np.stack([rows['scale_0'], rows['scale_1'], rows['scale_2']], 1), 1)
    return rot[np.arange(len(rows)), :, axis]  # column of R for the thinnest axis


def basis(up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors spanning the plane perpendicular to `up`."""
    a = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 0, 1.0])
    e1 = np.cross(up, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(up, e1)


def grid_cells(xy: np.ndarray, origin: np.ndarray) -> np.ndarray:
    return np.floor((xy - origin) / CELL).astype(int)


def dilate(mask: np.ndarray, cells: int) -> np.ndarray:
    """Binary dilation with a disc of radius `cells` (numpy only)."""
    out = mask.copy()
    for dy in range(-cells, cells + 1):
        for dx in range(-cells, cells + 1):
            if dx * dx + dy * dy > cells * cells:
                continue
            out |= np.roll(np.roll(mask, dy, 0), dx, 1)
    return out


def fit_plane(points: np.ndarray, weights: np.ndarray, up: np.ndarray, rng: np.random.Generator):
    """RANSAC plane, preferring planes facing `up`. Returns (point on plane, unit normal)."""
    best, best_score = None, -1.0
    for _ in range(300):
        p = points[rng.choice(len(points), 3, replace=False, p=weights / weights.sum())]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if n @ up < 0:
            n = -n
        if n @ up < 0.8:  # supports are roughly horizontal
            continue
        score = weights[np.abs((points - p[0]) @ n) < PLANE_TOL].sum()
        if score > best_score:
            best, best_score = (p[0], n), score
    if best is None:
        raise ValueError('no horizontal support surface found around the object')
    # Refine with least squares on the inliers.
    inliers = np.abs((points - best[0]) @ best[1]) < PLANE_TOL
    centroid = np.average(points[inliers], axis=0, weights=weights[inliers])
    _, _, vt = np.linalg.svd((points[inliers] - centroid) * np.sqrt(weights[inliers])[:, None], full_matrices=False)
    n = vt[-1] if vt[-1] @ up > 0 else -vt[-1]
    return centroid, n


SH_C0 = 0.28209479177387814  # zeroth spherical-harmonic band: rgb = 0.5 + SH_C0 * f_dc


def rgb_of(rows: np.ndarray) -> np.ndarray:
    """View-independent colour of each splat in [0, 1]."""
    return np.clip(0.5 + SH_C0 * np.stack([rows['f_dc_0'], rows['f_dc_1'], rows['f_dc_2']], 1), 0, 1)


def top_down_composite(cells: np.ndarray, height: np.ndarray, rgb: np.ndarray, alpha: np.ndarray,
                       origin: np.ndarray):
    """Alpha-composite each grid cell's splats from the top down, like a camera above.

    Returns (rgb per cell, cell centre xy, height where the cell becomes half opaque),
    for cells that reach at least half opacity.
    """
    order = np.lexsort((-height, cells[:, 1], cells[:, 0]))  # by cell, then top first
    cells, height, rgb, alpha = cells[order], height[order], rgb[order], np.minimum(alpha[order], 0.99)
    starts = np.flatnonzero(np.r_[True, (np.diff(cells, axis=0) != 0).any(1)])
    out_rgb, out_xy, out_h = [], [], []
    for a, b in zip(starts, np.r_[starts[1:], len(cells)]):
        transmit = np.cumprod(np.r_[1.0, 1 - alpha[a:b]])  # light left before each splat
        weight = transmit[:-1] * alpha[a:b]
        if transmit[-1] > 0.5:  # never becomes half opaque: not a real surface here
            continue
        out_rgb.append((weight[:, None] * rgb[a:b]).sum(0) / weight.sum())
        out_h.append(height[a:b][np.argmax(transmit[1:] <= 0.5)])
        out_xy.append(origin + (cells[a] + 0.5) * CELL)
    return np.array(out_rgb), np.array(out_xy), np.array(out_h)


def quaternion_z_to(n: np.ndarray) -> np.ndarray:
    """Quaternion (w, x, y, z) rotating the local z axis onto `n`."""
    z = np.array([0.0, 0, 1])
    d = float(z @ n)
    if d < -0.9999:
        return np.array([0.0, 1, 0, 0])
    v = np.cross(z, n)
    s = np.sqrt((1 + d) * 2)
    return np.array([s / 2, *(v / s)])


def fill_hole(background: np.ndarray, obj: np.ndarray, up: np.ndarray = UP, seed: int = 0):
    """Returns (background rows to keep: bool mask, patch rows, info dict)."""
    rng = np.random.default_rng(seed)
    e1, e2 = basis(up)
    bg_p, ob_p = positions(background), positions(obj)
    bg_op = opacity(background)
    flat_up = np.abs(thin_axis(background) @ up) > FLAT_ALIGN  # lies horizontally
    to2d = lambda p: np.stack([p @ e1, p @ e2], 1)
    bg_xy, ob_xy = to2d(bg_p), to2d(ob_p)

    # 1. Footprint on a grid covering the object plus the ring around it.
    pad = MARGIN + RING + CELL
    origin = ob_xy.min(0) - pad
    shape = tuple((np.ceil((ob_xy.max(0) + pad - origin) / CELL)).astype(int) + 1)
    occupied = np.zeros(shape, bool)
    c = grid_cells(ob_xy, origin)
    occupied[c[:, 0], c[:, 1]] = True
    footprint = dilate(occupied, int(round(MARGIN / CELL)))
    ring = dilate(footprint, int(round(RING / CELL))) & ~footprint

    # 2. Support surface near the object's base, fitted on the ring.
    base = np.percentile(ob_p @ up, 2)
    bc = grid_cells(bg_xy, origin)
    in_grid = (bc >= 0).all(1) & (bc[:, 0] < shape[0]) & (bc[:, 1] < shape[1])
    bc = np.where(in_grid[:, None], bc, 0)
    height = bg_p @ up - base
    near_base = in_grid & (height > SUPPORT_RANGE[0]) & (height < SUPPORT_RANGE[1]) & (bg_op > 0.3) & flat_up
    in_ring = near_base & ring[bc[:, 0], bc[:, 1]]
    if in_ring.sum() < 30:
        raise ValueError('too few background splats around the object to find its support surface')
    point, normal = fit_plane(bg_p[in_ring], bg_op[in_ring], up, rng)
    to_plane = (bg_p - point) @ normal

    # What the ring looks like from above: splats often stack in layers (dark backing
    # splats under the visible surface), so composite each ring cell top-down the way
    # the renderer would. That gives the visible colour and the visible surface height.
    band = in_grid & ring[bc[:, 0], bc[:, 1]] & (to_plane > -VIEW_BAND[0]) & (to_plane < VIEW_BAND[1]) & (bg_op > 0.02)
    cell_rgb, cell_xy, cell_height = top_down_composite(bc[band], to_plane[band], rgb_of(background[band]),
                                                       bg_op[band], origin)
    if len(cell_rgb) < 10:
        raise ValueError('too little visible surface around the object')
    surface = float(np.median(cell_height))
    point = point + surface * normal  # the visible surface, not the layer the fit found
    to_plane = (bg_p - point) @ normal
    near_plane = in_grid & (np.abs(to_plane) < PLANE_TOL)
    on_plane = near_plane & flat_up  # surface splats proper, for measuring coverage

    # 3. Holes: footprint cells whose surface coverage is well below the ring's.
    coverage = np.zeros(shape)
    np.add.at(coverage, (bc[on_plane, 0], bc[on_plane, 1]), bg_op[on_plane])
    typical = np.median(coverage[ring & (coverage > 0)]) if (ring & (coverage > 0)).any() else 1.0
    hole = footprint & (coverage < HOLE_COVERAGE * typical)

    # 4. Patch splats: one per hole cell, on the plane, coloured from nearby surface.
    hc = np.argwhere(hole)
    centers2d = origin + (hc + 0.5) * CELL
    # Lift the 2D cell centres onto the plane along `up`.
    flat = centers2d[:, :1] * e1 + centers2d[:, 1:] * e2
    lift = ((point - flat) @ normal) / (up @ normal)
    centers = flat + lift[:, None] * up
    # Colour each hole cell from the nearest ring cells' top-down colours, with a
    # brightness-trimmed mean so one bright wall edge or deep shadow cannot tint it.
    d2 = ((centers2d[:, None, :] - cell_xy[None, :, :]) ** 2).sum(-1)
    k = min(KNN, len(cell_xy))
    nearest = np.argpartition(d2, k - 1, axis=1)[:, :k]
    neighbours = cell_rgb[nearest]  # hole cells x k x 3
    order = np.argsort(neighbours.sum(-1), axis=1)
    lo, hi = int(k * TRIM), max(int(k * (1 - TRIM)), int(k * TRIM) + 1)
    colour = np.take_along_axis(neighbours, order[:, lo:hi, None], 1).mean(1)
    patch = np.zeros(len(hc), dtype=background.dtype)
    for i in range(3):
        patch[f'f_dc_{i}'] = (colour[:, i] - 0.5) / SH_C0  # back to the stored SH coefficient
    source = near_plane & ring[bc[:, 0], bc[:, 1]] & (bg_op > 0.3) & flat_up
    flatness = np.exp(np.stack([background['scale_0'], background['scale_1'], background['scale_2']], 1))[source].min(1)
    if not len(flatness):
        flatness = np.array([0.01])
    thin = float(np.clip(np.median(flatness), 0.003, 0.03))
    patch['x'], patch['y'], patch['z'] = centers.T
    patch['scale_0'] = patch['scale_1'] = np.log(CELL * 0.8)
    patch['scale_2'] = np.log(thin)
    q = quaternion_z_to(normal)
    for i, name in enumerate(['rot_0', 'rot_1', 'rot_2', 'rot_3']):
        patch[name] = q[i]
    # Opaque in the middle of the hole, fading in over FEATHER cells next to real surface.
    depth = np.zeros(shape)
    ring_in = hole.copy()
    for step in range(1, FEATHER + 1):
        ring_in &= ~dilate(~ring_in, 1)
        depth[ring_in] = step
    alpha = 0.45 + 0.5 * depth[hc[:, 0], hc[:, 1]] / FEATHER
    patch['opacity'] = np.log(alpha / (1 - alpha))  # stored as a logit

    # 5. Ghosts: see-through leftovers inside the footprint, above the surface, below
    # the object's top.
    top = np.percentile(ob_p @ up, 98) - base
    ghost = (in_grid & footprint[bc[:, 0], bc[:, 1]] & (to_plane > PLANE_TOL)
             & (height < top) & (bg_op < GHOST_OPACITY))
    info = {'hole_cells': int(len(hc)), 'footprint_cells': int(footprint.sum()), 'ghosts_removed': int(ghost.sum()),
            'plane_normal': normal.round(3).tolist(), 'surface_shift': round(surface, 3),
            'patch_rgb': colour.mean(0).round(3).tolist(), 'ring_cells': int(len(cell_rgb))}
    return ~ghost, patch, info


def fill_objects(background: np.ndarray, objects: list[tuple[str, np.ndarray]]):
    """Fill every object's hole in turn. Objects without a flat support are skipped."""
    report = []
    for name, obj in objects:
        try:
            keep, patch, info = fill_hole(background, obj)
        except ValueError as error:
            report.append((name, None, str(error)))
            continue
        background = np.concatenate([background[keep], patch])
        report.append((name, info, None))
    return background, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('background', type=Path)
    ap.add_argument('object', type=Path, help="an object's PLY, or an objects.json from segment_objects.py "
                                              'to fill every object it lists')
    ap.add_argument('out', type=Path)
    args = ap.parse_args()
    background = read_ply(args.background)
    if args.object.suffix == '.json':
        listing = json.loads(args.object.read_text(encoding='utf-8'))['objects']
        objects = [(f"{o['id']:02d} {o['label']}", read_ply(args.object.parent / o['ply'])) for o in listing]
    else:
        objects = [(args.object.stem, read_ply(args.object))]
    filled, report = fill_objects(background, objects)
    write_ply(args.out, filled)
    for name, info, error in report:
        if error:
            print(f'{name}: skipped ({error})')
        else:
            print(f'{name}: {info["hole_cells"]} patch splats, {info["ghosts_removed"]} ghosts removed, '
                  f'patch colour {info["patch_rgb"]}')
    done = sum(1 for _, info, _ in report if info)
    print(f'filled {done} of {len(report)} objects -> {args.out} ({len(filled)} splats)')


if __name__ == '__main__':
    main()
