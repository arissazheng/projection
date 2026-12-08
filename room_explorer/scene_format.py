"""Shared file names and viewer settings for exported rooms."""

import json
from pathlib import Path


OBJECT_BACKGROUND = 'scene_without_objects.ply'
# Written by `python -m room_explorer.fill_holes BACKGROUND objects.json OUT`: the
# background with the floor or tabletop under each object patched. When it sits beside
# OBJECT_BACKGROUND, the server serves it in that file's place.
OBJECT_BACKGROUND_FILLED = 'scene_without_objects_filled.ply'
# Written by `python -m room_explorer.clean_objects OBJECTS_DIR`: the background with object splats
# that segmentation missed moved into the objects. Served in preference to both files above.
OBJECT_BACKGROUND_CLEAN = 'scene_without_objects_clean.ply'


def write_viewer_settings(result: Path, camera: dict) -> None:
    # The pinned SuperSplat v2 settings schema requires every post-effect even when disabled.
    settings = {
        'version': 2,
        'tonemapping': 'none',
        'highPrecisionRendering': False,
        'background': {'color': [0, 0, 0]},
        'postEffectSettings': {
            'sharpness': {'enabled': False, 'amount': 0},
            'bloom': {'enabled': False, 'intensity': 0.1, 'blurLevel': 2},
            'grading': {'enabled': False, 'brightness': 1, 'contrast': 1, 'saturation': 1, 'tint': [1, 1, 1]},
            'vignette': {'enabled': False, 'intensity': 0.5, 'inner': 0.3, 'outer': 0.75, 'curvature': 1},
            'fringing': {'enabled': False, 'intensity': 0.5},
        },
        'cameras': [{'initial': camera}],
        'animTracks': [],
        'annotations': [],
        'startMode': 'default',
    }
    (result / 'settings.json').write_text(json.dumps(settings), encoding='utf-8')
