"""Probe CPU stereo on a registered monocular COLMAP image pair.

This is a feasibility diagnostic, not metric depth or ground truth. The
output directory contains private images and should remain outside the repo.
Requires pycolmap, opencv-python-headless, and numpy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pycolmap

from .camera_geometry import colmap_simple_radial_to_opencv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True, help='COLMAP sparse model directory')
    parser.add_argument('--images', type=Path, required=True, help='Extracted frame directory')
    parser.add_argument('--left', required=True, help='Left image name inside the model')
    parser.add_argument('--right', required=True, help='Right image name inside the model')
    parser.add_argument('--output', type=Path, required=True, help='New private output directory')
    parser.add_argument('--num-disparities', type=int, default=64)
    args = parser.parse_args()
    if args.num_disparities <= 0 or args.num_disparities % 16:
        parser.error('num-disparities must be a positive multiple of 16')
    model = pycolmap.Reconstruction(args.model)
    views = {view.name: view for view in model.images.values() if view.has_pose}
    left, right = views[args.left], views[args.right]
    if left.camera_id != right.camera_id:
        raise ValueError('This diagnostic requires the same calibrated camera for both views')
    camera = model.cameras[left.camera_id]
    if camera.model_name != 'SIMPLE_RADIAL':
        raise ValueError('This diagnostic currently supports SIMPLE_RADIAL cameras only')
    K, distortion = colmap_simple_radial_to_opencv(camera.params)
    left_pose, right_pose = left.cam_from_world(), right.cam_from_world()
    R = right_pose.rotation.matrix() @ left_pose.rotation.matrix().T
    t = (right_pose.translation - R @ left_pose.translation).reshape(3, 1)
    size = (camera.width, camera.height)
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(K, distortion, K, distortion, size, R, t, flags=cv2.CALIB_ZERO_DISPARITY, alpha=1)
    if abs(P2[1, 3]) > abs(P2[0, 3]) or P2[0, 3] >= 0:
        raise ValueError('This diagnostic needs a horizontal pair with positive left disparity; choose another pair or swap views')
    image_left = cv2.imread(str(args.images / args.left), cv2.IMREAD_GRAYSCALE)
    image_right = cv2.imread(str(args.images / args.right), cv2.IMREAD_GRAYSCALE)
    if image_left is None or image_right is None or image_left.shape != (size[1], size[0]) or image_right.shape != image_left.shape:
        raise ValueError('Images must exist and match the calibrated camera size')
    maps_l = cv2.initUndistortRectifyMap(K, distortion, R1, P1, size, cv2.CV_32FC1)
    maps_r = cv2.initUndistortRectifyMap(K, distortion, R2, P2, size, cv2.CV_32FC1)
    rect_l = cv2.remap(image_left, *maps_l, cv2.INTER_LINEAR)
    rect_r = cv2.remap(image_right, *maps_r, cv2.INTER_LINEAR)
    stereo = cv2.StereoSGBM_create(minDisparity=0, numDisparities=args.num_disparities, blockSize=5,
                                   P1=8*25, P2=32*25, disp12MaxDiff=1, uniquenessRatio=10,
                                   speckleWindowSize=50, speckleRange=2)
    disparity = stereo.compute(rect_l, rect_r).astype(np.float32) / 16
    points_l = {p.point3D_id: p.xy for p in left.points2D if p.has_point3D()}
    points_r = {p.point3D_id: p.xy for p in right.points2D if p.has_point3D()}
    shared = sorted(points_l.keys() & points_r.keys())
    if not shared:
        raise ValueError('The selected views have no shared sparse points')
    # COLMAP features are corner-based; OpenCV pixel centers are integer-valued.
    xy_l = np.array([points_l[p] for p in shared], dtype=np.float64) - .5
    xy_r = np.array([points_r[p] for p in shared], dtype=np.float64) - .5
    xy_l = cv2.undistortPoints(xy_l[:, None, :], K, distortion, R=R1, P=P1)[:, 0, :]
    xy_r = cv2.undistortPoints(xy_r[:, None, :], K, distortion, R=R2, P=P2)[:, 0, :]
    ij = np.rint(xy_l).astype(int)
    inside = (ij[:, 0] >= 0) & (ij[:, 0] < size[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < size[1])
    selected = np.flatnonzero(inside)
    dense = disparity[ij[selected, 1], ij[selected, 0]]
    selected = selected[dense > 0]
    dense = dense[dense > 0]
    sparse = xy_l[selected, 0] - xy_r[selected, 0]
    errors = np.abs(dense - sparse)
    result = {'left': args.left, 'right': args.right, 'num_disparities': args.num_disparities,
              'rectification_alpha': 1, 'shared_sparse_tracks': len(shared),
              'comparable_tracks': len(errors), 'within_3px': int((errors <= 3).sum()),
              'median_disparity_disagreement_px': float(np.median(errors)) if len(errors) else None,
              'positive_disparity_fraction': float((disparity > 0).mean()),
              'metric_scale': 'unknown', 'note': 'Sparse tracks are internal checks, not independent depth ground truth.'}
    args.output.mkdir(parents=True, exist_ok=False)
    np.save(args.output / 'disparity.npy', disparity)
    if not cv2.imwrite(str(args.output / 'rectified_left.png'), rect_l):
        raise OSError('Could not save rectified image')
    (args.output / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
