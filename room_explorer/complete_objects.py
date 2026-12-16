"""Absorb translucent leftovers into each object so nothing stays behind when it moves.

Segmentation drops low-opacity splats (glass, haze at edges) into the background.
They render as a ghost of the object after it is moved. This pass moves background
splats that sit within a few splat-spacings of an object into that object
(nearest object wins), within its padded box and not below its base.
Usage: python -m room_explorer.complete_objects OBJECTS_DIR [--reach 6]
"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from room_explorer.ply import read_ply, write_ply


def xyz(r):
    return np.stack([r['x'], r['y'], r['z']], 1).astype(float)


def complete(d: Path, reach: float = 15.0, pad: float = 0.15, max_opacity: float = 0.6, max_size: float = 3.0, only=None):
    meta = json.loads((d / 'objects.json').read_text())
    bg = read_ply(d / 'scene_without_objects.ply')
    bp = xyz(bg)
    translucent = 1 / (1 + np.exp(-bg['opacity'].astype(float))) < max_opacity  # opaque splats are real background
    objs = [read_ply(d / o['ply']) for o in meta['objects']]
    best = np.full(len(bp), np.inf); owner = np.full(len(bp), -1)
    for i, o in enumerate(objs):
        if only is not None and i not in only:
            continue
        p = xyz(o)
        nn, _ = cKDTree(p).query(p, k=2)
        med = np.median(nn[:, 1])
        lo, hi = np.percentile(p, 1, 0), np.percentile(p, 99, 0)
        ext = hi - lo
        box = np.all((bp >= lo - pad * ext) & (bp <= hi + pad * ext), 1)
        box &= translucent & (bp[:, 1] <= hi[1] - 0.05 * ext[1])  # y down: not below the object's base
        dist, _ = cKDTree(p).query(bp)
        small = np.exp(np.stack([bg['scale_0'], bg['scale_1'], bg['scale_2']], 1).astype(float)).max(1) <= max_size * np.percentile(np.exp(np.stack([o['scale_0'], o['scale_1'], o['scale_2']], 1).astype(float)).max(1), 90)
        box &= small
        ok = box & (dist < reach * med) & (dist / med < best)
        best[ok] = dist[ok] / med; owner[ok] = i
    out = {}
    for i, o in enumerate(meta['objects']):
        m = owner == i
        out[o['label']] = int(m.sum())
        if m.any():
            write_ply(d / o['ply'], np.concatenate([objs[i], bg[m]]))
            o['splats'] = len(objs[i]) + int(m.sum())
            o['completed'] = int(m.sum())
    write_ply(d / 'scene_without_objects.ply', bg[owner < 0])
    # Keep the existing filled background (re-running fill_holes on bigger objects deletes far too much):
    # just drop the splats that moved into an object from it.
    ff = d / 'scene_without_objects_filled.ply'
    if ff.exists():
        filled = read_ply(ff)
        gone = set(map(tuple, np.round(bp[owner >= 0], 5)))
        keep = np.array([tuple(k) not in gone for k in np.round(xyz(filled), 5)])
        write_ply(ff, filled[keep])
        out['removed_from_filled'] = int((~keep).sum())
    (d / 'objects.json').write_text(json.dumps(meta, indent=1))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dir', type=Path); ap.add_argument('--reach', type=float, default=15.0); ap.add_argument('--pad', type=float, default=0.15); ap.add_argument('--max-opacity', type=float, default=0.6); ap.add_argument('--max-size', type=float, default=3.0); ap.add_argument('--objects', type=int, nargs='+', default=None); a = ap.parse_args()
    print(complete(a.dir, a.reach, a.pad, a.max_opacity, a.max_size, a.objects))
