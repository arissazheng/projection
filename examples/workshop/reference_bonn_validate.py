"""Project measured Bonn Leica returns into RGB-D cameras, with no surface completion."""
import argparse
import asyncio
import os
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial.transform import Rotation, Slerp
from tqdm import tqdm


ROS = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.]])
MARKER = np.array([[1.0157, .1828, -.2389, .0113], [.0009, -.8431, -.6413, -.0098],
                   [-.3009, .6147, -.8085, .0111], [0, 0, 0, 1.]])
FX, FY, CX, CY = 542.822841, 542.576870, 315.593520, 237.756098
DISTORTION = (.039903, -.099343, -.000730, -.000144, 0.)
DEPTH_SCALE = 5000.0


def cache_laser(root, stride):
    cache = os.path.join(root, f'laser_xyz_stride{stride}.npy')
    if os.path.exists(cache):
        return np.load(cache, mmap_mode='r')
    with ZipFile(os.path.join(root, 'groundtruth_1mm_section.zip')) as archive:
        with archive.open('rgbd_bonn_groundtruth_1mm_section.ply') as stream:
            assert stream.readline() == b'ply\n'
            count = None
            for line in stream:
                if line.startswith(b'element vertex '):
                    count = int(line.split()[-1])
                if line.strip() == b'end_header':
                    break
            assert count is not None
            output = np.lib.format.open_memmap(cache + '.tmp', mode='w+', dtype=np.float32,
                                              shape=((count + stride - 1) // stride, 3))
            rows_in = rows_out = 0
            reader = pd.read_csv(stream, sep=r'\s+', header=None, usecols=[0, 1, 2],
                                 dtype=np.float32, chunksize=500_000)
            for chunk in tqdm(reader, total=(count + 499_999) // 500_000, desc='Reading Leica points'):
                xyz = chunk.to_numpy()[(-rows_in) % stride::stride]
                output[rows_out:rows_out + len(xyz)] = xyz
                rows_in += len(chunk)
                rows_out += len(xyz)
            assert rows_in == count and rows_out == len(output)
            output.flush()
            os.replace(cache + '.tmp', cache)
    return np.load(cache, mmap_mode='r')


def interpolated_poses(root, times):
    mocap = np.loadtxt(os.path.join(root, 'groundtruth.txt'))
    t = mocap[:, 0] - mocap[0, 0]
    assert np.all(np.diff(t) > 0)
    query = times - mocap[0, 0]
    if np.any((query < 0) | (query > t[-1])):
        raise ValueError(f'Depth timestamps extend beyond mocap coverage: {query.min()}, {query.max()} vs {t[-1]}')
    translations = np.column_stack([np.interp(query, t, mocap[:, i]) for i in (1, 2, 3)])
    rotations = Slerp(t, Rotation.from_quat(mocap[:, 4:]))(query).as_matrix()
    poses = np.broadcast_to(np.eye(4), (len(query), 4, 4)).copy()
    poses[:, :3, :3] = rotations
    poses[:, :3, 3] = translations
    return ROS @ poses @ ROS @ MARKER


def project(points, camera_to_cloud, shape, distorted=True):
    cloud_to_camera = np.linalg.inv(camera_to_cloud).astype(np.float32)
    zbuffer = np.full(np.prod(shape), np.inf, dtype=np.float32)
    counts = np.zeros(np.prod(shape), dtype=np.int32)
    for start in range(0, len(points), 1_000_000):
        world = points[start:start + 1_000_000]
        camera = world @ cloud_to_camera[:3, :3].T + cloud_to_camera[:3, 3]
        z = camera[:, 2]
        camera = camera[(z > .15) & (z < 12)]
        x, y, z = camera.T
        x = x / z
        y = y / z
        # Exclude off-camera rays before applying a polynomial calibrated over the sensor.
        # Beyond this conservative bound the polynomial can fold rays into the image.
        in_ray_domain = (np.abs(x) <= .80) & (np.abs(y) <= .65)
        x, y, z = x[in_ray_domain], y[in_ray_domain], z[in_ray_domain]
        if distorted:
            r2 = x*x + y*y
            k1, k2, p1, p2, k3 = DISTORTION
            rad = 1 + r2 * (k1 + r2 * (k2 + r2*k3))
            x, y = (x * rad + 2*p1*x*y + p2*(r2 + 2*x*x),
                    y * rad + p1*(r2 + 2*y*y) + 2*p2*x*y)
        u = np.rint(x * FX + CX).astype(np.int32)
        v = np.rint(y * FY + CY).astype(np.int32)
        keep = (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
        key = v[keep] * shape[1] + u[keep]
        np.minimum.at(zbuffer, key, z[keep])
        np.add.at(counts, key, 1)
    return zbuffer.reshape(shape), counts.reshape(shape)


def laser_strata(laser):
    finite = np.isfinite(laser)
    low = minimum_filter(laser, size=5)
    high = maximum_filter(np.where(finite, laser, -np.inf), size=5)
    dense = minimum_filter(finite, size=3)
    jump = high - low
    interior = dense & (jump < .020)
    near = dense & (jump > .100) & (laser <= low + .020)
    far = dense & (jump > .100) & (laser >= high - .020)
    return {'all': finite, 'interior': interior, 'boundary_near': near, 'boundary_far': far}


def summarize(laser, depth, frame, mode):
    rows = []
    for label, sites in laser_strata(laser).items():
        measured = sites & (depth > 0)
        delta = 1000.0 * (depth[measured] - laser[measured])
        n = len(delta)
        rows.append(dict(frame=frame, population=label, mode=mode, laser_pixels=int(sites.sum()),
                         sensor_pixels=int(np.count_nonzero(depth)), paired_pixels=n,
                         median_signed_mm=float(np.median(delta)) if n else None,
                         median_abs_mm=float(np.median(np.abs(delta))) if n else None,
                         p90_abs_mm=float(np.quantile(np.abs(delta), .9)) if n else None,
                         within_15mm=float(np.mean(np.abs(delta) <= 15)) if n else None))
    return rows


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='data/public_workshop/bonn_reference')
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--pilot', action='store_true', help='Check only first frame and distortion convention.')
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    root = os.path.join(args.root, 'rgbd_bonn_static_close_far')
    files = sorted(name for name in os.listdir(os.path.join(root, 'depth')) if name.endswith('.png'))
    coverage = np.loadtxt(os.path.join(root, 'groundtruth.txt'), usecols=0)
    usable = [name for name in files if coverage[0] <= float(name[:-4]) <= coverage[-1]]
    print(f'Depth files outside mocap coverage: {sorted(set(files) - set(usable))}')
    files = usable[:1] if args.pilot else usable[1:]
    times = np.array([float(name[:-4]) for name in files])
    poses = interpolated_poses(root, times)
    points = cache_laser(args.root, args.stride)
    print(f'Laser points used: {len(points):,}; marker linear singular values: {np.linalg.svd(MARKER[:3, :3], compute_uv=False)}')
    rows = []
    for file, pose in tqdm(list(zip(files, poses)), desc='Projecting Leica points'):
        depth = np.asarray(Image.open(os.path.join(root, 'depth', file))) / DEPTH_SCALE
        if args.pilot:
            print('Sensor depth p05/p50/p95 in metres:', np.quantile(depth[depth > 0], [.05, .50, .95]))
        for mode in ('distorted', 'pinhole'):
            laser, counts = project(points, pose, depth.shape, distorted=mode == 'distorted')
            frame_rows = summarize(laser, depth, file[:-4], mode)
            for row in frame_rows:
                print(row)
            rows.extend(frame_rows)
            if not args.pilot and mode == 'distorted':
                np.savez_compressed(os.path.join(args.root, f'laser_depth_{file[:-4]}.npz'),
                                    depth_m=laser, n_projected=counts, camera_to_laser=pose)
    pd.DataFrame(rows).to_csv(os.path.join(args.root, 'alignment_pilot.csv' if args.pilot else 'alignment.csv'), index=False)
    if args.capture:
        import qualia

        table = qualia.table('workshop-bonn-laser-alignment', title='Bonn sensor depth against independently scanned geometry')
        print(await table.write(rows, row_ids=[f"{r['frame']}:{r['population']}:{r['mode']}" for r in rows]))


if __name__ == '__main__':
    asyncio.run(main())
