"""Shared room catalog and portable scene assets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

from .scene_format import OBJECT_BACKGROUND, OBJECT_BACKGROUND_CLEAN, OBJECT_BACKGROUND_FILLED


ROOM_PREVIEW = 'preview.webp'
SCENE_MODEL = 'scene.ply'
SCENE_SETTINGS = 'settings.json'
OBJECT_MANIFEST = 'objects.json'
CAPTURE_FILE = 'capture.json'


class BundledRoom(NamedTuple):
    folder: str
    title: str
    slug: str | None = None


BUNDLED_ROOMS = {
    'kitchen-interactive': BundledRoom('andys_kitchen_interactive', "Andy's Kitchen"),
    'arissa-kitchen-6-interactive': BundledRoom('arissa_kitchen_6_interactive', "Arissa's Kitchen"),
    'db0e02db-3c9c-44a5-b748-97b58b11f1eb': BundledRoom(
        'andys_kitchen_living_room', "Andy's Kitchen + Living Room", 'kitchen-living-room'),
    'hallway-clear': BundledRoom('hallway_clear', 'Hallway'),
    '1d9ba403-8a8c-408e-8708-a0cc6f378343': BundledRoom(
        'andys_kitchen', "Andy's Kitchen · Original", 'andys-kitchen-original'),
    'arissa-kitchen-6': BundledRoom('arissa_kitchen_6', "Arissa's Kitchen · Original"),
    'room1': BundledRoom('jimmy_segmentation_test', 'Jimmy Segmentation Test'),
}


def is_ply(path: Path) -> bool:
    try:
        with path.open('rb') as model:
            return model.readline(5).strip() == b'ply'
    except FileNotFoundError:
        return False


def object_names(manifest: Path) -> list[str]:
    """Read the same object filenames used by the viewer."""
    try:
        entries = json.loads(manifest.read_text(encoding='utf-8'))['objects']
        names = [entry['ply'] for entry in entries]
    except (KeyError, TypeError) as error:
        raise ValueError('objects.json must list the PLY file for each object.') from error
    if any(not isinstance(name, str) or Path(name).name != name or not name.endswith('.ply') for name in names):
        raise ValueError('Object filenames must be PLY files inside the objects folder.')
    return names


def object_background(objects: Path, available=is_ply) -> Path | None:
    manifest = objects / OBJECT_MANIFEST
    if not manifest.is_file():
        return None
    candidates = [objects / OBJECT_BACKGROUND_FILLED, objects / OBJECT_BACKGROUND]
    clean = objects / OBJECT_BACKGROUND_CLEAN
    if clean.is_file():
        names = object_names(manifest)
        if names and all(name.endswith('_clean.ply') and available(objects / name) for name in names):
            candidates.insert(0, clean)
    return next((path for path in candidates if available(path)), None)


def object_scene_available(scene: Path) -> bool:
    return object_background(scene / 'objects') is not None
