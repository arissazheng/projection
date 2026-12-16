"""Before/after from the viewer's own start camera (settings.json): exactly the view you get on load.
python tools/viewer_view.py SCENE_DIR_A SCENE_DIR_B OUT.png --object 1
Rows: A, B. Columns: kettle in place | kettle moved (full frame) | zoom on the original spot after the move.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from tools.leftover_check import render, xyz
from room_explorer.ply import read_ply

ap = argparse.ArgumentParser(); ap.add_argument('a', type=Path); ap.add_argument('b', type=Path); ap.add_argument('out', type=Path)
ap.add_argument('--object', type=int, default=1); ap.add_argument("--width", type=int, default=900); ap.add_argument("--zoom", type=float, default=2.2)
args = ap.parse_args()
st = json.loads((args.a / 'settings.json').read_text())['cameras'][0]['initial']
pos = np.array(st['position'])
k0 = xyz(read_ply(args.a / 'objects' / f'object_{args.object:02d}.ply'))
lo0, hi0 = np.percentile(k0, 1, 0), np.percentile(k0, 99, 0)
tgt = (lo0 + hi0) / 2  # same spot as the viewer's start camera, just turned to face the object
fov = float(np.degrees(2 * np.arctan(np.linalg.norm(hi0 - lo0) * args.zoom / np.linalg.norm(tgt - pos))))
fwd = (tgt - pos) / np.linalg.norm(tgt - pos)
right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right)
down = np.cross(right, fwd)
cam = (pos, fwd, right, down); W = args.width
f = W / 2 / np.tan(np.radians(fov / 2))
proj = lambda q: (W / 2 + f * ((q - pos) @ right) / ((q - pos) @ fwd), W / 2 + f * ((q - pos) @ down) / ((q - pos) @ fwd))
fig, ax = plt.subplots(2, 2, figsize=(13, 13))
for row, d in enumerate((args.a, args.b)):
    od = d / 'objects'
    meta = json.loads((od / 'objects.json').read_text())['objects']
    bg = read_ply(od / 'scene_without_objects_filled.ply')
    objs = [read_ply(od / o['ply']) for o in meta]
    k = objs[args.object]; kp = xyz(k)
    shift = right * np.linalg.norm(hi0 - lo0) * 0.9
    moved = k.copy()
    for i, c in enumerate('xyz'):
        moved[c] = k[c] + shift[i]
    others = [(o, None) for j, o in enumerate(objs) if j != args.object]
    before = render([(bg, None)] + others + [(k, None)], cam, fov, W=W)
    after = render([(bg, None)] + others + [(moved, None)], cam, fov, W=W)
    for c, (img, t) in enumerate(((before, 'kettle in place'), (after, 'kettle moved right'))):
        ax[row, c].imshow(img); ax[row, c].set_xticks([]); ax[row, c].set_yticks([])
        ax[row, c].set_title(f'{d.name}: {t}', fontsize=12)
fig.tight_layout(); fig.savefig(args.out, dpi=70)
