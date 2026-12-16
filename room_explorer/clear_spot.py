"""Delete background splats that paint an object's old spot, as seen from the viewer's start camera.

After an object is moved, the background splats that were drawn over it still show there: big, faint
haze splats between the camera and the object, plus wall or patch splats right behind it. They are not
part of the object, so segmentation never moved them. This finds every background splat that contributes
visibly to the pixels of the object's body from the start camera (settings.json) and deletes it.
It is view-specific: it cleans the view people start from, and other angles may show other haze.
Usage: python -m room_explorer.clear_spot SCENE_DIR --object 1 [--min-paint 0.02] [--dry-run]
SCENE_DIR holds settings.json and objects/.
"""
import argparse, json
from pathlib import Path
import numpy as np
from room_explorer.ply import read_ply, write_ply
from room_explorer.splat_project import cov2d, xyz

W = 600


def painters(bg, obj, start_pos, min_paint=0.02):
    p = xyz(obj)
    lo, hi = np.percentile(p, 1, 0), np.percentile(p, 99, 0)
    ctr = (lo + hi) / 2; diag = np.linalg.norm(hi - lo)
    pos = np.asarray(start_pos, float)
    fwd = ctr - pos; dist = np.linalg.norm(fwd); fwd /= dist
    right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right); down = np.cross(right, fwd)
    Rc = np.stack([right, down, fwd])
    f = W / 2 / np.tan(np.arctan(diag * 1.1 / dist))
    cv, pc = cov2d(bg, pos, Rc, f)
    z = pc[:, 2]; ok = z > 0.05
    u = W / 2 + f * pc[:, 0] / np.where(ok, z, 1); v = W / 2 + f * pc[:, 1] / np.where(ok, z, 1)
    corners = np.array([[x, y, zz] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for zz in (lo[2], hi[2])])
    q = (corners - pos) @ Rc.T
    cu, cvv = W / 2 + f * q[:, 0] / q[:, 2], W / 2 + f * q[:, 1] / q[:, 2]
    us = np.linspace(cu.min() + 0.2 * np.ptp(cu), cu.max() - 0.2 * np.ptp(cu), 5)
    vs = np.linspace(cvv.min() + 0.1 * np.ptp(cvv), cvv.min() + 0.6 * np.ptp(cvv), 5)  # the body, not the base
    A = 1 / (1 + np.exp(-bg['opacity'].astype(float))); inv = np.linalg.inv(cv); paint = np.zeros(len(bg))
    for uu in us:
        for vv in vs:
            dx, dy = uu - u, vv - v
            paint += np.where(ok, A * np.exp(-0.5 * (inv[:, 0, 0] * dx * dx + 2 * inv[:, 0, 1] * dx * dy + inv[:, 1, 1] * dy * dy)), 0)
    return paint / 25 > min_paint


def run(scene: Path, object_id: int, min_paint=0.02, dry_run=False):
    d = scene / 'objects'
    meta = json.loads((d / 'objects.json').read_text())['objects']
    obj = read_ply(d / meta[object_id]['ply'])
    pos = json.loads((scene / 'settings.json').read_text())['cameras'][0]['initial']['position']
    res = {}
    for name in ('scene_without_objects_filled.ply', 'scene_without_objects.ply'):
        if not (d / name).exists():
            continue
        bg = read_ply(d / name)
        m = painters(bg, obj, pos, min_paint)
        res[name] = int(m.sum())
        if not dry_run:
            write_ply(d / name, bg[~m])
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('scene', type=Path); ap.add_argument('--object', type=int, required=True)
    ap.add_argument('--min-paint', type=float, default=0.02); ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(); print(run(a.scene, a.object, a.min_paint, a.dry_run))
