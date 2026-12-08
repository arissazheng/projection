"""Move an object's contact base (plate, rim, feet) into the object.

The segmentation cut leaves whatever touches the support surface in the background. This pass
fits the support surface from the ring around the object (a local plane, so it follows
the actual counter), then moves background splats under the object's base footprint that sit
above that surface and are not flat counter-coloured surface into the object.
Usage: python -m room_explorer.complete_base OBJECTS_DIR --objects 1 [--radius 1.1 --min-height 0.03 --max-sat 0.2]
"""
import argparse, json
from pathlib import Path
import numpy as np
from room_explorer.ply import read_ply, write_ply
from room_explorer.fill_holes import thin_axis

UP = np.array([0.0, -1.0, 0.0])
xyz = lambda r: np.stack([r['x'], r['y'], r['z']], 1).astype(float)
alpha = lambda r: 1 / (1 + np.exp(-r['opacity'].astype(float)))


def base_candidates(obj, bg, radius=1.1, min_height=0.03, max_sat=0.2, min_alpha=0.1):
    p, b = xyz(obj), xyz(bg)
    h_o = p @ UP
    H = np.ptp(np.percentile(h_o, [1, 99]))
    low = p[h_o < np.percentile(h_o, 1) + 0.12 * H]
    c = np.median(low[:, [0, 2]], 0)
    rb = np.percentile(np.linalg.norm(low[:, [0, 2]] - c, axis=1), 90)
    rad = np.linalg.norm(b[:, [0, 2]] - c, axis=1)
    hb, A = b @ UP, alpha(bg)
    rgb = np.clip(0.5 + 0.2820948 * np.stack([bg['f_dc_0'], bg['f_dc_1'], bg['f_dc_2']], 1).astype(float), 0, 1)
    sat = rgb.max(1) - rgb.min(1)
    flat = np.abs(thin_axis(bg) @ UP) > 0.8
    base_h = np.percentile(h_o, 1)
    ring = (rad > 1.8 * rb) & (rad < 3.5 * rb) & (A > 0.3) & flat & (np.abs(hb - base_h) < 0.3 * H)
    if ring.sum() < 20:
        return np.zeros(len(bg), bool)
    X = np.c_[b[ring][:, 0] - c[0], b[ring][:, 2] - c[1], np.ones(ring.sum())]
    coef = np.linalg.lstsq(X, hb[ring], rcond=None)[0]   # local support plane: h = a x + b z + c
    dh = (hb - (coef[2] + coef[0] * (b[:, 0] - c[0]) + coef[1] * (b[:, 2] - c[1]))) / H
    return (rad < radius * rb) & (A > min_alpha) & (dh > min_height) & (dh < 0.5) & ((~flat) | (sat < max_sat))


def run(d: Path, ids, **kw):
    meta = json.loads((d / 'objects.json').read_text())
    bg = read_ply(d / 'scene_without_objects.ply')
    take = np.zeros(len(bg), bool)
    res = {}
    for i in ids:
        o = meta['objects'][i]
        obj = read_ply(d / o['ply'])
        m = base_candidates(obj, bg, **kw) & ~take
        take |= m
        res[o['label']] = int(m.sum())
        if m.any():
            write_ply(d / o['ply'], np.concatenate([obj, bg[m]]))
            o['splats'] = len(obj) + int(m.sum()); o['base_completed'] = int(m.sum())
    write_ply(d / 'scene_without_objects.ply', bg[~take])
    ff = d / 'scene_without_objects_filled.ply'
    if ff.exists():
        filled = read_ply(ff)
        gone = set(map(tuple, np.round(xyz(bg)[take], 5)))
        keep = np.array([tuple(k) not in gone for k in np.round(xyz(filled), 5)])
        write_ply(ff, filled[keep]); res['removed_from_filled'] = int((~keep).sum())
    (d / 'objects.json').write_text(json.dumps(meta, indent=1))
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dir', type=Path); ap.add_argument('--objects', type=int, nargs='+', required=True)
    ap.add_argument('--radius', type=float, default=1.1); ap.add_argument('--min-height', type=float, default=0.03); ap.add_argument('--max-sat', type=float, default=0.2); ap.add_argument('--min-alpha', type=float, default=0.1)
    a = ap.parse_args()
    print(run(a.dir, a.objects, radius=a.radius, min_height=a.min_height, max_sat=a.max_sat, min_alpha=a.min_alpha))
