"""Leftover check: move one object and see what stays behind.

python tools/leftover_check.py OBJECTS_DIR_BEFORE OBJECTS_DIR_AFTER OUT.png [--object 1]

Row 1 = BEFORE dir, row 2 = AFTER dir. Panels per row:
 original spot | after moving | background only at original spot (leftovers magenta) | moved part only
"""
import argparse, json, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from room_explorer.ply import read_ply
from room_explorer.splat_project import cov2d

S = 0.2820948
sig = lambda x: 1 / (1 + np.exp(-x))
xyz = lambda r: np.stack([r['x'], r['y'], r['z']], 1).astype(float)
rgb = lambda r: np.clip(0.5 + S * np.stack([r['f_dc_0'], r['f_dc_1'], r['f_dc_2']], 1).astype(float), 0, 1)
siz = lambda r: np.exp(np.stack([r['scale_0'], r['scale_1'], r['scale_2']], 1).astype(float)).max(1)
alpha = lambda r: sig(r['opacity'].astype(float))


def camera(center, ext, pos):
    """The viewer's own start position, aimed at the object (y is down)."""
    pos = np.asarray(pos, float)
    fwd = center - pos; dist = np.linalg.norm(fwd); fwd /= dist
    right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right)
    down = np.cross(right, fwd)
    fov = float(np.degrees(2 * np.arctan(ext * 1.3 / dist)))  # object fills ~1/3 of frame
    return (pos, fwd, right, down), fov


def render(parts, cam, fov, W=420, bgcol=0.08, znear=0.05):
    """parts: list of (rows, colour override or None). Back-to-front alpha compositing of 2D gaussians."""
    pos, fwd, right, down = cam
    Rc = np.stack([right, down, fwd])
    f = W / 2 / np.tan(np.radians(fov / 2))
    U, V, Z, C, A, CV = [], [], [], [], [], []
    for rows, col in parts:
        if len(rows) == 0:
            continue
        cv, pc = cov2d(rows, pos, Rc, f)
        z = pc[:, 2]
        u = W / 2 + f * pc[:, 0] / np.where(z > 0.05, z, 1)
        v = W / 2 + f * pc[:, 1] / np.where(z > 0.05, z, 1)
        rad = np.clip(3 * np.sqrt(np.linalg.eigvalsh(cv)[:, 1]), 1, 60)
        ok = (z > znear) & (u > -rad) & (u < W + rad) & (v > -rad) & (v < W + rad)
        c = rgb(rows) if col is None else np.broadcast_to(col, (len(rows), 3))
        U.append(u[ok]); V.append(v[ok]); Z.append(z[ok]); C.append(c[ok]); A.append(alpha(rows)[ok]); CV.append(cv[ok])
    img = np.full((W, W, 3), bgcol)
    if not U:
        return img
    U, V, Z, C, A, CV = map(np.concatenate, (U, V, Z, C, A, CV))
    inv = np.linalg.inv(CV)
    rad = np.clip(3 * np.sqrt(np.linalg.eigvalsh(CV)[:, 1]), 1, 60)
    for i in np.argsort(-Z):
        u, v, r = U[i], V[i], rad[i]
        x0, x1, y0, y1 = int(max(u - r, 0)), int(min(u + r + 1, W)), int(max(v - r, 0)), int(min(v + r + 1, W))
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx, dy = xx - u, yy - v
        m = inv[i]
        a = np.minimum(A[i] * np.exp(-0.5 * (m[0, 0] * dx * dx + 2 * m[0, 1] * dx * dy + m[1, 1] * dy * dy)), 0.99)
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a[..., None]) + C[i] * a[..., None]
    return img


def analyse(d: Path, idx: int, orig_obj, shift, region):
    meta = json.loads((d / 'objects.json').read_text())
    o = meta['objects'][idx]
    obj = read_ply(d / o['ply'])
    bg = read_ply(d / 'scene_without_objects.ply')
    filled = read_ply(d / 'scene_without_objects_filled.ply')
    lo, hi = region
    inb = np.all((xyz(bg) >= lo) & (xyz(bg) <= hi), 1) & (xyz(bg)[:, 1] <= hi[1] - 0.05 * (hi - lo)[1] - 0.15 * (hi - lo)[1])  # above the base: counter is not a leftover
    left = bg[inb]
    a_left = alpha(left)
    # solid scenery dragged into the object: object splats beyond the original object that are opaque
    extra = max(len(obj) - len(orig_obj), 0)
    added = obj[len(orig_obj):] if extra else obj[:0]
    solid = int((alpha(added) > 0.5).sum()) if extra else 0
    return dict(label=o['label'], obj=obj, bg=bg, filled=filled, left=left, inb=inb,
                left_mass=float(a_left.sum()), left_n=len(left), left_solid=int((a_left > 0.5).sum()),
                n_obj=len(obj), pulled_solid=solid)


def rotate_cam(cam, center, yaw_deg):
    """Orbit the camera about the vertical axis through the object (keeps the aim at the object)."""
    pos, fwd, right, down = cam
    t = np.radians(yaw_deg)
    Ry = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    pos2 = center + Ry @ (pos - center)
    fwd2 = center - pos2; fwd2 /= np.linalg.norm(fwd2)
    right2 = np.cross(fwd2, [0, 1, 0]); right2 /= np.linalg.norm(right2)
    return pos2, fwd2, right2, np.cross(right2, fwd2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir', type=Path); ap.add_argument('out', type=Path)
    ap.add_argument('--object', type=int, default=1)
    ap.add_argument('--pad', type=float, default=0.15)
    ap.add_argument('--yaws', type=float, nargs='+', default=[0, 45, 90])
    ap.add_argument('--orig-dir', type=Path, default=None, help='dir holding the unmodified *.orig.ply (default: dir)')
    a = ap.parse_args()
    od = a.orig_dir or a.dir
    f0 = od / f'object_{a.object:02d}.orig.ply'
    orig = read_ply(f0 if f0.exists() else od / f'object_{a.object:02d}.ply')
    p = xyz(orig)
    lo, hi = np.percentile(p, 1, 0), np.percentile(p, 99, 0)
    ext = hi - lo
    region = (lo - a.pad * ext, hi + a.pad * ext)
    center = (lo + hi) / 2
    size = float(np.linalg.norm(ext))
    st = json.loads((od.parent / 'settings.json').read_text())['cameras'][0]['initial']
    cam0, fov = camera(center, size, st['position'])
    shift = cam0[2] * size * 0.9  # world-fixed sideways move, ~1.5x the object's width
    r = analyse(a.dir, a.object, orig, shift, region)
    big = float(np.percentile(siz(r['obj'][:len(orig)]), 90)) * 3
    added = r['obj'][len(orig):]
    r['pulled_big'] = int((siz(added) > big).sum()) if len(added) else 0
    box = lambda q: np.all((xyz(q) >= center - 9) & (xyz(q) <= center + 9), 1)
    scene, near_bg = r['filled'][box(r['filled'])], r['bg'][box(r['bg'])]
    mv = r['obj'].copy()
    for k, sft in zip('xyz', shift):
        mv[k] = r['obj'][k] + sft
    q = xyz(near_bg)
    flag = np.all((q >= region[0]) & (q <= region[1]), 1) & (alpha(near_bg) < 0.9) & (q[:, 1] <= region[1][1] - 0.05 * ext[1] - 0.15 * ext[1])
    magenta = np.array([1.0, 0.0, 1.0])
    titles = ['original spot', 'after moving', 'what stays at the spot\n(leftovers in magenta)', 'what moved']
    fig, axes = plt.subplots(len(a.yaws), 4, figsize=(17, 4.5 * len(a.yaws)))
    axes = np.atleast_2d(axes)
    for row, yaw in enumerate(a.yaws):
        cam = rotate_cam(cam0, center, yaw)
        panels = [render([(near_bg, None), (r['obj'], None)], cam, fov), render([(scene, None), (mv, None)], cam, fov),
                  render([(near_bg[~flag], None), (near_bg[flag], magenta)], cam, fov), render([(mv, None)], cam, fov)]
        for c in range(4):
            ax = axes[row, c]; ax.imshow(panels[c]); ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(titles[c], fontsize=10)
        axes[row, 0].set_ylabel(f'view {yaw:.0f} deg', fontsize=11)
    axes[-1, 2].set_xlabel(f"{r['left_n']} splats left in object's space, total opacity {r['left_mass']:.0f}, {r['left_solid']} solid", fontsize=9)
    axes[-1, 3].set_xlabel(f"{r['n_obj']} splats moved; pulled in from scenery: {r['pulled_solid']} solid, {r['pulled_big']} oversized", fontsize=9)
    fig.suptitle(f"Move-the-object check: {r['label']}  [{a.dir}]", fontsize=12)
    fig.tight_layout(); fig.savefig(a.out, dpi=80)
    print({k: r[k] for k in ('label', 'n_obj', 'left_n', 'left_mass', 'left_solid', 'pulled_solid', 'pulled_big')})


if __name__ == '__main__':
    main()
