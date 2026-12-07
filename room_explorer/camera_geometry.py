"""Backproject optical-axis depth using an explicit camera calibration.

This helper does not estimate depth, metric scale, gravity, or camera poses.
It is independent of the frozen TUM-specific replay implementation.
"""
from __future__ import annotations

import numpy as np


def colmap_simple_radial_to_opencv(params):
    """Convert COLMAP SIMPLE_RADIAL intrinsics to OpenCV pixel coordinates.

    COLMAP's first pixel center is (0.5, 0.5); OpenCV uses (0, 0).
    The focal length and radial coefficient do not change.
    """
    values = np.asarray(params, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all() or values[0] <= 0:
        raise ValueError('expected finite SIMPLE_RADIAL parameters (f, cx, cy, k) with f > 0')
    f, cx, cy, k = values
    K = np.array([[f, 0., cx - .5], [0., f, cy - .5], [0., 0., 1.]])
    return K, np.array([k, 0., 0., 0., 0.])


def backproject_depth(depth, intrinsics, *, mask=None, distortion=None):
    """Return pixel coordinates and camera-frame 3D points for valid depth.

    ``depth[v, u]`` is optical-axis Z, not ray length. Its units are preserved
    in the returned 3D coordinates, so metric output requires metric input.
    ``intrinsics`` is a zero-skew 3x3 pinhole matrix in OpenCV's convention,
    where the center of the first pixel is (0, 0). Convert COLMAP intrinsics
    with ``colmap_simple_radial_to_opencv`` before using a COLMAP camera.
    ``distortion`` may be OpenCV coefficients for the input pixel grid; if
    omitted, pixels are assumed already undistorted. ``mask`` selects pixels.
    Pixel coordinates are returned as integer (u, v) pairs in row-major order.
    """
    depth = np.asarray(depth, dtype=float)
    K = np.asarray(intrinsics, dtype=float)
    if depth.ndim != 2:
        raise ValueError('depth must be a two-dimensional array')
    if (K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0
            or not np.allclose(K[2], [0, 0, 1]) or K[0, 1] != 0 or K[1, 0] != 0):
        raise ValueError('intrinsics must be a finite zero-skew pinhole matrix with positive focal lengths')
    if mask is None:
        selected = np.ones(depth.shape, dtype=bool)
    else:
        selected = np.asarray(mask, dtype=bool)
        if selected.shape != depth.shape:
            raise ValueError('mask and depth must have the same shape')
    coeff = None
    if distortion is not None:
        coeff = np.asarray(distortion, dtype=float).reshape(-1)
        if len(coeff) not in (4, 5, 8, 12, 14) or not np.isfinite(coeff).all():
            raise ValueError('distortion must contain 4, 5, 8, 12, or 14 finite OpenCV coefficients')
    selected = selected & np.isfinite(depth) & (depth > 0)
    v, u = np.nonzero(selected)
    pixels = np.column_stack((u, v))
    if len(pixels) == 0:
        return pixels, np.empty((0, 3), dtype=float)
    if coeff is None:
        xy = np.column_stack(((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]))
    else:
        import cv2
        xy = cv2.undistortPoints(pixels.astype(float).reshape(-1, 1, 2), K, coeff).reshape(-1, 2)
    z = depth[v, u]
    points = np.column_stack((xy[:, 0] * z, xy[:, 1] * z, z))
    return pixels, points
