"""Sample hypothesized support interfaces and check them in held-out TUM views."""
from __future__ import annotations

import numpy as np

from . import support_ray_pilot as rays
from .contact_evidence import PatchEvidence, classify_patch


def interface_sites(child_xy, parent_box, contact_height, *, pitch_m=.010, minimum_sites=4):
    """Use equal-weight XY cells in the observed child footprint over the parent."""
    lo, hi = np.asarray(parent_box)[:, :2]
    xy = child_xy[((child_xy >= lo) & (child_xy <= hi)).all(axis=1)]
    if not len(xy):
        return np.empty((0, 3))
    cells = np.floor((xy - lo) / pitch_m).astype(int)
    unique, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    if len(unique) < minimum_sites:
        return np.empty((0, 3))
    centers = np.column_stack([np.bincount(inverse, weights=xy[:, dimension]) / counts for dimension in range(2)])
    return np.column_stack((centers, np.full(len(centers), contact_height)))


def verifier(origin, views, *, depth_loader=rays.depth, intrinsics=(rays.FX, rays.FY, rays.CX, rays.CY)):
    """Return a callback for a fixed set of position-separated witness views."""
    images = [depth_loader(view) for view in views]

    def assess(child_xy, parent_box, contact_height):
        sites = interface_sites(child_xy, parent_box, contact_height)
        if not len(sites) or not views:
            return PatchEvidence('unknown', 0., 0., 1.)
        residual, clean = map(np.stack, zip(*(
            rays.observe(sites + origin, view, depth_image=image, intrinsics=intrinsics)
            for view, image in zip(views, images)
        )))
        return classify_patch(residual, clean)

    return assess
