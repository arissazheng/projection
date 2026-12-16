"""Replace a room's blurry ceiling with a smooth one.

    python -m room_explorer.smooth_ceiling <room folder> [ceiling y]

The room folder holds scene.ply (and objects/, if segmented); it is changed in place.

The video barely saw the ceiling, so training left large smeared splats there. This hides
the splats at and above the ceiling height (opacity to zero, so row order and labels.npy
stay valid) and appends a thin dense layer of flat splats on the ceiling plane, coloured
from a heavily blurred map of what the original splats showed there, so the light and
shadow gradients stay. +y is down in the PLY.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage
from room_explorer.ply import read_ply, write_ply

room = Path(sys.argv[1])
ceil_y = float(sys.argv[2]) if len(sys.argv) > 2 else -0.37
CELL, SPACING, BLUR, BAND, LOW, MARGIN = 0.05, 0.012, 0.25, 0.06, -0.2, 2

rows = read_ply(room / 'scene.ply')
m = np.stack([rows['x'], rows['y'], rows['z']], 1)
op = 1 / (1 + np.exp(-rows['opacity']))
SH0 = 0.28209479177387814
dc = np.stack([rows[f'f_dc_{i}'] for i in range(3)], 1)

# Where the ceiling is: floor-plan cells holding splats near the ceiling height.
near = (np.abs(m[:, 1] - ceil_y) < 0.08) & (op > 0.2)
x0, z0 = np.percentile(m[:, 0], 0.5) - 0.2, np.percentile(m[:, 2], 0.5) - 0.2
grid = lambda q: (np.floor((q[:, 0] - x0) / CELL).astype(int), np.floor((q[:, 2] - z0) / CELL).astype(int))
gx, gz = grid(m[near])
shape = (gx.max() + 4, gz.max() + 4)
count = np.zeros(shape); np.add.at(count, (gx, gz), 1)
# The smear leaves gaps; close them wide so no blurry patch survives between ceiling cells.
area = ndimage.binary_fill_holes(ndimage.binary_closing(np.pad(count >= 1, 6), iterations=5))[6:-6, 6:-6]
area = ndimage.binary_opening(area, iterations=1)
print(f'ceiling cells {area.sum()} (of {(count >= 1).sum()} with any splat near the ceiling)')

# Colour map: opacity-weighted mean colour of the ceiling splats per cell, blurred wide and
# filled out to the whole area, so it keeps the real light fall-off but none of the smear.
w = op[near]
csum = np.zeros(shape + (3,)); wsum = np.zeros(shape)
np.add.at(csum, (gx, gz), dc[near] * w[:, None]); np.add.at(wsum, (gx, gz), w)
sig = BLUR / CELL
blur_w = ndimage.gaussian_filter(wsum, sig)
colour = np.stack([ndimage.gaussian_filter(csum[..., i], sig) for i in range(3)], -1) / np.maximum(blur_w, 1e-6)[..., None]

# Hide what is at and above the ceiling inside its area (not the walls around it).
ax, az = grid(m)
inside = (ax >= 0) & (az >= 0) & (ax < shape[0]) & (az < shape[1])
inside[inside] = area[ax[inside], az[inside]]
# Away from the walls the smear hangs well below the ceiling, down to the cabinet tops.
interior = ndimage.binary_erosion(area, iterations=MARGIN)
deep = (ax >= 0) & (az >= 0) & (ax < shape[0]) & (az < shape[1])
deep[deep] = interior[ax[deep], az[deep]]
hide = (inside & (m[:, 1] < ceil_y + BAND)) | (deep & (m[:, 1] < LOW))
print(f'ceiling at y={ceil_y}, area {area.sum() * CELL * CELL:.2f} sq units, hiding {hide.sum()} splats')

# New splats on a jittered grid over the area.
rng = np.random.default_rng(0)
xs = np.arange(x0, x0 + shape[0] * CELL, SPACING); zs = np.arange(z0, z0 + shape[1] * CELL, SPACING)
X, Z = np.meshgrid(xs, zs, indexing='ij'); X = X.ravel(); Z = Z.ravel()
X += rng.uniform(-0.3, 0.3, X.shape) * SPACING; Z += rng.uniform(-0.3, 0.3, Z.shape) * SPACING
cx, cz = np.floor((X - x0) / CELL).astype(int), np.floor((Z - z0) / CELL).astype(int)
ok = (cx >= 0) & (cz >= 0) & (cx < shape[0]) & (cz < shape[1])
X, Z, cx, cz = X[ok], Z[ok], cx[ok], cz[ok]
keep = area[cx, cz]
X, Z, cx, cz = X[keep], Z[keep], cx[keep], cz[keep]
# Smooth colour per new splat (bilinear from the cell map) plus faint grain so it is not flat.
fx, fz = (X - x0) / CELL - 0.5, (Z - z0) / CELL - 0.5
col = np.stack([ndimage.map_coordinates(colour[..., i], [fx, fz], order=1, mode='nearest') for i in range(3)], 1)
col += rng.normal(0, 0.012, (len(X), 1))
new = np.zeros(len(X), rows.dtype)
new['x'], new['y'], new['z'] = X, ceil_y + rng.normal(0, 0.0015, len(X)), Z
for i in range(3): new[f'f_dc_{i}'] = col[:, i]
new['opacity'] = np.log(0.97 / 0.03)
new['scale_0'] = new['scale_2'] = np.log(SPACING * 0.9)
new['scale_1'] = np.log(0.0015)
new['rot_0'] = 1.0
print('adding', len(new), 'ceiling splats')

out = rows.copy()
out['opacity'][hide] = -20.0
write_ply(room / 'scene.ply', np.concatenate([out, new]))
labels_path = room / 'objects' / 'labels.npy'
if labels_path.exists():
    labels = np.load(labels_path)
    bg = out[labels < 0]
    write_ply(room / 'objects' / 'scene_without_objects.ply', np.concatenate([bg, new]))
    np.save(labels_path, np.concatenate([labels, np.full(len(new), -1, labels.dtype)]))
print('done')
