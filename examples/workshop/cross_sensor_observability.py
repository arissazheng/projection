"""Run the frozen depth-probe scoring with different sensors for reference and evidence."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat
from tqdm import tqdm

from depth_observability import OFFSETS_MM, anchor_queries, probe_rows, write_csv
from room_explorer.support_ray_pilot import observe

FRAME_IDS = (0, 32, 64, 96, 128, 160, 192, 220)


def read_sensor(folder):
    poses = np.load(folder / 'cam0_wrt_table.npy') @ np.load(folder / 'camera_poses.npy')
    result = []
    for i in FRAME_IDS:
        name = f'{i:04}'
        meta = loadmat(folder / 'meta' / f'{name}.mat')
        k = meta['intrinsic_matrix']
        intrinsics = tuple(float(k[r, c]) for r, c in [(0, 0), (1, 1), (0, 2), (1, 2)])
        with Image.open(folder / 'depth' / f'{name}.png') as src:
            d = np.asarray(src, dtype=float) / meta['factor_depth'].item()
        with Image.open(folder / 'label' / f'{name}.png') as src:
            label = np.asarray(src)
        assert d.shape == label.shape and d.ndim == 2
        r, t = poses[i, :3, :3], poses[i, :3, 3]
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-4)
        assert np.linalg.det(r) > .999 and t[2] > 0
        result.append(((i, None, t, r), d, intrinsics, label))
    return result


def nearest(query, candidates, minimum, maximum=.65):
    distance = [np.linalg.norm(query[2] - c[0][2]) for c in candidates]
    return [candidates[i] for i in np.argsort(distance) if minimum <= distance[i] <= maximum
            and query[3][:, 2] @ candidates[i][0][3][:, 2] >= .50]


def separated(frames, count):
    for selection in combinations(frames, count):
        if all(np.linalg.norm(a[0][2] - b[0][2]) >= .035 for a, b in combinations(selection, 2)):
            return list(selection)
    return []


def read_residual(points, view):
    pose, d, k, _ = view
    return observe(points, pose, depth_image=d, intrinsics=k)


def alignment_check(anchor, other):
    pose, d, k, label = anchor
    # Development-independent geometric check on known table-height pixels,
    # performed in the closest view; it is never supplied to a method.
    fx, fy, cx, cy = k
    vv, uu = np.where((label == 0) & (d >= .45) & (d <= 2.0))
    vv, uu = vv[::40], uu[::40]
    rays = np.column_stack(((uu-cx)/fx, (vv-cy)/fy, np.ones(len(vv))))
    xyz = (rays * d[vv, uu, None]) @ pose[3].T + pose[2]
    xyz = xyz[np.abs(xyz[:, 2]) <= .018]
    residual, clean = read_residual(xyz, other)
    within = float(np.mean(clean & (np.abs(residual) < .030))) if len(xyz) else 0.
    median = float(np.median(np.abs(residual[clean]))) if clean.any() else float('nan')
    return len(xyz), within, median


def run(root, ref_sensor):
    camera = {'kinect': 'realsense', 'realsense': 'kinect'}
    anchors = read_sensor(root / ref_sensor)
    witness = read_sensor(root / camera[ref_sensor])
    scene = f'graspnet_{root.name[-4:]}_{ref_sensor}'
    rows, audit = [], []
    for anchor in tqdm(anchors, desc=scene):
        pose, d, k, _ = anchor
        closest = nearest(pose, witness, 0)
        chosen = separated(nearest(pose, witness, .035), 4)
        checks = separated(nearest(pose, [a for a in anchors if a[0][0] != pose[0]], .035), 2)
        if not (closest and chosen and checks):
            continue
        n, agree, median = alignment_check(anchor, closest[0])
        ok = n >= 100 and agree >= .40 and median <= .015
        audit.append(dict(scene=scene, reference=pose[0], plane_samples=n, within_30mm=agree,
                          median_error_mm=median * 1000, passed=ok,
                          witness_ids=','.join(str(a[0][0]) for a in chosen),
                          check_ids=','.join(str(a[0][0]) for a in checks)))
        if not ok:
            continue
        points, edge = anchor_queries(d, pose, k)
        residual, clean = map(np.stack, zip(*(read_residual(points, v) for v in chosen + checks)))
        residual = residual.reshape(6, len(OFFSETS_MM), len(edge))
        rows.extend(probe_rows(residual, clean.reshape(residual.shape), edge,
                              scene, 'confirmation', int(pose[0]), 'native'))
    return rows, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--scenes', nargs='+', default=['scene_0017', 'scene_0114'])
    args = p.parse_args()
    counts, audit = [], []
    for scene in args.scenes:
        for sensor in ('kinect', 'realsense'):
            rs, checks = run(args.root / scene, sensor)
            counts.extend(rs)
            audit.extend(checks)
            print(f'{scene} {sensor}: {sum(x["passed"] for x in checks)}/{len(checks)} geometry checks passed', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    if audit:
        write_csv(args.out / 'registration_audit.csv', audit)
    if counts:
        write_csv(args.out / 'probe_counts.csv', counts)


if __name__ == '__main__':
    main()
