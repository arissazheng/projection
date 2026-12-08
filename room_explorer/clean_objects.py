"""Reduce the ghost an object leaves behind when it is moved.

    python -m room_explorer.clean_objects OBJECTS_DIR

Segmentation misses some of an object's splats. They stay in the background, so when the
object is dragged away a dark, partial copy remains where it stood. This moves background
splats that touch the object's solid body into the object:

- touch: within one VOXEL of an opaque object splat (26-neighbour voxel test),
- body: above the object's lowest BASE_SHARE of height, so the counter or stovetop it stands
  on stays in the room,
- visible: opacity above MIN_OPACITY.

It then thickens each object's splats (see LAYERS) so moved objects do not turn see-through.

"Up" is the room's support-surface normal, fitted around each object by
room_explorer.fill_holes and pooled over objects, because captured rooms are rarely level.
The original files are kept: cleaned objects are written as object_XX_clean.ply, objects.json
points at them (original names kept under "ply_original"), and the background the viewer shows
(the hole-filled one if present) minus the moved splats is written as scene_without_objects_clean.ply,
which the server prefers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .fill_holes import (FLAT_ALIGN, MARGIN, RING, SUPPORT_RANGE, UP, basis, dilate, fit_plane,
                         opacity, positions, thin_axis)
from .ply import read_ply, write_ply
from .scene_format import OBJECT_BACKGROUND, OBJECT_BACKGROUND_CLEAN, OBJECT_BACKGROUND_FILLED

VOXEL = 0.02  # scene units; objects here are about 0.15-0.3 across
SOLID = 0.2  # object splats at least this opaque define its body
BASE_SHARE = 12  # percent of the object's height, from the bottom, left alone
MIN_OPACITY = 0.05
OUTLINE_CELL = 0.015  # top-down outline grid, scene units
# Objects reconstructed inside a room are mostly faint splats (90th-percentile opacity 0.14-0.29 in
# the interactive kitchen) that only look solid against the background they were fitted with.
# Moved elsewhere they turn see-through. Each object splat's opacity a becomes 1 - (1 - a)^LAYERS,
# as if it were stacked LAYERS times, which keeps opaque splats opaque and thickens faint ones.
LAYERS = 2.5


def surface_normal(background: np.ndarray, obj: np.ndarray, up: np.ndarray = UP, seed: int = 0) -> np.ndarray:
    """Normal of the support surface around one object (the tilt only; see fill_holes.fill_hole)."""
    rng = np.random.default_rng(seed)
    cell = 0.12
    e1, e2 = basis(up)
    bg_p, ob_p = positions(background), positions(obj)
    to2d = lambda p: np.stack([p @ e1, p @ e2], 1)  # noqa: E731
    bg_xy, ob_xy = to2d(bg_p), to2d(ob_p)
    pad = MARGIN + RING + cell
    origin = ob_xy.min(0) - pad
    shape = tuple((np.ceil((ob_xy.max(0) + pad - origin) / cell)).astype(int) + 1)
    occupied = np.zeros(shape, bool)
    c = np.floor((ob_xy - origin) / cell).astype(int)
    occupied[c[:, 0], c[:, 1]] = True
    footprint = dilate(occupied, int(round(MARGIN / cell)))
    ring = dilate(footprint, int(round(RING / cell))) & ~footprint
    bc = np.floor((bg_xy - origin) / cell).astype(int)
    in_grid = (bc >= 0).all(1) & (bc[:, 0] < shape[0]) & (bc[:, 1] < shape[1])
    bc = np.where(in_grid[:, None], bc, 0)
    height = bg_p @ up - np.percentile(ob_p @ up, 2)
    flat_up = np.abs(thin_axis(background) @ up) > FLAT_ALIGN
    near = in_grid & (height > SUPPORT_RANGE[0]) & (height < SUPPORT_RANGE[1]) & (opacity(background) > 0.3) & flat_up
    in_ring = near & ring[bc[:, 0], bc[:, 1]]
    if in_ring.sum() < 30:
        raise ValueError('too few background splats around the object')
    return fit_plane(bg_p[in_ring], opacity(background)[in_ring], up, rng)[1]


def room_up(background: np.ndarray, objects: list[np.ndarray]) -> np.ndarray:
    normals = []
    for obj in objects:
        try:
            normals.append(surface_normal(background, obj))
        except ValueError:
            pass
    if not normals:
        return UP
    n = np.median(np.array(normals), axis=0)
    return n / np.linalg.norm(n)


def voxel_keys(points: np.ndarray, origin: np.ndarray) -> np.ndarray:
    v = np.floor((points - origin) / VOXEL).astype(np.int64)
    return (v[:, 0] * 1_000_003 + v[:, 1]) * 1_000_003 + v[:, 2]


def erode(mask: np.ndarray, cells: int) -> np.ndarray:
    return ~dilate(~mask, cells)


class Outline:
    """The object's solid outline seen from above (perpendicular to `up`), on a fine grid."""

    def __init__(self, solid: np.ndarray, up: np.ndarray):
        self.e1, self.e2 = basis(up)
        xy = self.flat(solid)
        self.origin = xy.min(0) - 4 * OUTLINE_CELL
        self.shape = tuple((np.ceil((xy.max(0) + 4 * OUTLINE_CELL - self.origin) / OUTLINE_CELL)).astype(int) + 1)
        occupied = np.zeros(self.shape, bool)
        c = self.cells(solid)
        occupied[c[:, 0], c[:, 1]] = True
        self.body = erode(dilate(occupied, 1), 1)  # close small gaps between splats
        self.core = erode(self.body, 1)
        self.near = dilate(self.body, 1)

    def flat(self, p: np.ndarray) -> np.ndarray:
        return np.stack([p @ self.e1, p @ self.e2], 1)

    def cells(self, p: np.ndarray) -> np.ndarray:
        return np.floor((self.flat(p) - self.origin) / OUTLINE_CELL).astype(int)

    def contains(self, p: np.ndarray, mask: np.ndarray) -> np.ndarray:
        c = self.cells(p)
        ok = (c >= 0).all(1) & (c[:, 0] < self.shape[0]) & (c[:, 1] < self.shape[1])
        c = np.where(ok[:, None], c, 0)
        return ok & mask[c[:, 0], c[:, 1]]


def solid_body(obj: np.ndarray) -> np.ndarray:
    p = positions(obj)
    body = p[opacity(obj) > SOLID]
    return body if len(body) >= 20 else p


def leftovers(background: np.ndarray, obj: np.ndarray, up: np.ndarray, outline: Outline) -> np.ndarray:
    """Mask of background splats that belong to the object's body."""
    ob_p, bg_p = positions(obj), positions(background)
    body = solid_body(obj)
    origin = body.min(0) - 4 * VOXEL
    offsets = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]) * VOXEL
    grown = np.unique(np.concatenate([voxel_keys(body + o, origin) for o in offsets]))
    lo, hi = body.min(0) - 2 * VOXEL, body.max(0) + 2 * VOXEL
    candidate = np.flatnonzero(np.all((bg_p > lo) & (bg_p < hi), axis=1) & (opacity(background) > MIN_OPACITY))
    touching = np.isin(voxel_keys(bg_p[candidate], origin), grown)
    heights = ob_p @ up
    floor = np.percentile(heights, 1) + BASE_SHARE / 100 * (np.percentile(heights, 99) - np.percentile(heights, 1))
    above = bg_p[candidate] @ up > floor
    # Touching is not enough: the wall or counter behind an object touches it too. Keep only splats
    # inside the object's own outline.
    inside = outline.contains(bg_p[candidate], outline.body)
    mask = np.zeros(len(background), bool)
    mask[candidate[touching & above & inside]] = True
    return mask


def thicken(rows: np.ndarray, outline: Outline) -> np.ndarray:
    """Boost opacity inside the outline's core; leave the rim as fitted so edges stay soft, not fuzzy."""
    rows = rows.copy()
    core = outline.contains(positions(rows), outline.core)
    a = opacity(rows)[core]
    a = np.clip(1 - (1 - a) ** LAYERS, 1e-4, 1 - 1e-4)
    rows['opacity'][core] = np.log(a / (1 - a))  # stored as a logit
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('objects_dir', type=Path)
    args = ap.parse_args()
    folder = args.objects_dir
    manifest = json.loads((folder / 'objects.json').read_text(encoding='utf-8'))
    # Start from what the viewer shows: the hole-filled background when there is one. Refitting the
    # fill after moving splats is unstable (its plane fit can jump and strip the room), so the fill is
    # kept as made and only the leftovers are lifted out of it.
    source = folder / (OBJECT_BACKGROUND_FILLED if (folder / OBJECT_BACKGROUND_FILLED).is_file() else OBJECT_BACKGROUND)
    background = read_ply(source)
    entries = manifest['objects']
    originals = [read_ply(folder / e.get('ply_original', e['ply'])) for e in entries]
    up = room_up(read_ply(folder / OBJECT_BACKGROUND), originals)
    print(f'room up {np.round(up, 3).tolist()} (the PLY axis is {UP.tolist()}); background {source.name}')
    for entry, obj in zip(entries, originals):
        outline = Outline(solid_body(obj), up)
        moved = leftovers(background, obj, up, outline)
        # Faint splats outside the outline are the silhouette halo, fitted to blend the object's edge into
        # what was behind it. Carried along they show the old background as a fuzzy rim; left in place they
        # draw a ghost of the object's outline. Drop them; the filled background already covers that spot.
        halo = (opacity(obj) < SOLID) & ~outline.contains(positions(obj), outline.near)
        rows = thicken(np.concatenate([obj[~halo], background[moved]]), outline)
        background = background[~moved]
        name = Path(entry.get('ply_original', entry['ply'])).stem + '_clean.ply'
        write_ply(folder / name, rows, comment='Cleaned by room_explorer/clean_objects.py')
        entry['ply_original'] = entry.get('ply_original', entry['ply'])
        entry['ply'], entry['splats'] = name, int(len(rows))
        print(f"{entry['label']}: {int(moved.sum())} leftovers moved in, {int(halo.sum())} halo splats dropped "
              f" ({len(obj)} -> {len(rows)})")
    write_ply(folder / OBJECT_BACKGROUND_CLEAN, background, comment=f'{source.name} cleaned by room_explorer/clean_objects.py')
    (folder / 'objects.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'background {len(background)} splats -> {folder / OBJECT_BACKGROUND_CLEAN}')


if __name__ == '__main__':
    main()
