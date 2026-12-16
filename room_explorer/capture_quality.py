"""Judge, right after camera alignment, whether a capture will hold together in 3D.

A splat scene only places a surface at the right depth if the camera saw it from
noticeably different positions (parallax). A capture filmed from one spot aligns fine
but breaks apart as soon as you walk. The numbers here come straight from COLMAP's
cameras and 3D points, so they are ready minutes before training finishes:

- room_to_motion: median distance from the first camera to the room's surfaces,
  divided by how far the camera travelled (90th percentile distance from the first
  camera). Small means the camera moved through the room. A capture filmed mostly from
  one spot scores several times higher than one that walked through it.
- triangulation: for each 3D point, the widest angle between two cameras that saw it.
  Points seen from directions only a degree or two apart have badly defined depth.
- cameras: every aligned camera position in viewer coordinates, so the viewer can keep
  people near where the capture actually went.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pycolmap

from .bundled_rooms import CAPTURE_FILE

VIEWER_AXES = np.array([-1.0, -1.0, 1.0])  # SuperSplat flips the PLY's x and y on load
WELL_TRIANGULATED_DEG = 5.0  # a point counts as well placed above this angle
MAX_RAYS = 16  # cameras per point used to estimate its widest angle
# Grade by room_to_motion (lower is better), checked against the share of well-placed points.
# Calibrated on captures rendered from a real room: walking through it scored 1.6, turning
# in place 4.7, and shuffling a few centimetres while turning 18.7. room_to_motion leads
# because pure rotation can still produce plausible-looking triangulation angles.
GOOD_RATIO, POOR_RATIO = 2.0, 4.0
MIN_WELL_PLACED = {'good': 0.6, 'fair': 0.3}

ADVICE = {
    'good': 'Good capture: the camera moved through the room, so walking should hold together.',
    'fair': ('Fair capture: some areas were only seen from a distance and may smear when you walk '
             'close to them. Re-film those areas while moving the camera past them.'),
    'poor': ('Poor capture: the camera barely moved compared with the size of the room, so surfaces '
             'will break apart as you walk. Re-film while walking through the room, past each area '
             'you want to explore.'),
}


def triangulation_angles(model: pycolmap.Reconstruction, centers: dict[int, np.ndarray],
                         rng: np.random.Generator) -> np.ndarray:
    """Widest angle (degrees) between the cameras that observed each 3D point."""
    angles = []
    for point in model.points3D.values():
        ids = [element.image_id for element in point.track.elements]
        ids = [i for i in dict.fromkeys(ids) if i in centers]
        if len(ids) < 2:
            continue
        if len(ids) > MAX_RAYS:
            ids = list(rng.choice(ids, MAX_RAYS, replace=False))
        rays = np.array([centers[i] for i in ids]) - point.xyz
        rays /= np.linalg.norm(rays, axis=1, keepdims=True) + 1e-12
        cos = np.clip((rays @ rays.T).min(), -1.0, 1.0)
        angles.append(np.degrees(np.arccos(cos)))
    return np.array(angles)


def assess(model: pycolmap.Reconstruction, frames: int, seed: int = 0) -> dict:
    """Capture quality for a model already oriented by reconstruction.orient_model."""
    images = sorted((model.image(i) for i in model.reg_image_ids()), key=lambda image: image.name)
    centers = {image.image_id: np.asarray(image.projection_center()) for image in images}
    path = np.array([centers[image.image_id] for image in images])
    start = path[0]
    travel = float(np.percentile(np.linalg.norm(path - start, axis=1), 90))
    points = np.array([p.xyz for p in model.points3D.values()])
    depth = float(np.median(np.linalg.norm(points - start, axis=1))) if len(points) else float('inf')
    ratio = depth / max(travel, 1e-6)

    angles = triangulation_angles(model, centers, np.random.default_rng(seed))
    well_placed = float((angles >= WELL_TRIANGULATED_DEG).mean()) if len(angles) else 0.0
    median_angle = float(np.median(angles)) if len(angles) else 0.0

    grade = 'good' if ratio <= GOOD_RATIO else 'fair' if ratio <= POOR_RATIO else 'poor'
    # Many poorly placed points pull the grade down even when the camera travelled.
    if grade == 'good' and well_placed < MIN_WELL_PLACED['good']:
        grade = 'fair'
    if grade == 'fair' and well_placed < MIN_WELL_PLACED['fair']:
        grade = 'poor'

    return {
        'version': 1,
        'grade': grade,
        'advice': ADVICE[grade],
        'room_to_motion': round(ratio, 2),
        'median_triangulation_deg': round(median_angle, 1),
        'well_triangulated_share': round(well_placed, 2),
        'aligned': len(images),
        'frames': frames,
        'travel': round(travel, 3),
        'cameras': [[round(float(v), 3) for v in c * VIEWER_AXES] for c in path],
    }


def summary(quality: dict) -> str:
    """One line for build status and logs."""
    return (f"{quality['grade'].capitalize()} capture: room {quality['room_to_motion']:.1f}x the camera's travel, "
            f"{quality['well_triangulated_share']:.0%} of points seen from well-separated views")


def write_capture(result: Path, quality: dict) -> None:
    (result / CAPTURE_FILE).write_text(json.dumps(quality), encoding='utf-8')


def public_grade(quality: dict) -> dict:
    return {**{key: value for key, value in quality.items() if key != 'cameras'}, 'summary': summary(quality)}
