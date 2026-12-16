"""Room assets shared by the server and the static viewer."""

from pathlib import Path

from .scene_format import OBJECT_BACKGROUND


ROOM_PREVIEW = 'preview.webp'
BUNDLED_ROOMS = {
    'kitchen-interactive': ('andys_kitchen_interactive', "Andy's Kitchen"),
    'arissa-kitchen-6-interactive': ('arissa_kitchen_6_interactive', "Arissa's Kitchen"),
    'db0e02db-3c9c-44a5-b748-97b58b11f1eb': ('andys_kitchen_living_room', "Andy's Kitchen + Living Room"),
    'hallway-clear': ('hallway_clear', 'Hallway'),
}


def is_ply(path: Path) -> bool:
    try:
        with path.open('rb') as model:
            return model.readline(5).strip() == b'ply'
    except FileNotFoundError:
        return False


def object_scene_available(scene: Path) -> bool:
    objects = scene / 'objects'
    return (objects / 'objects.json').is_file() and is_ply(objects / OBJECT_BACKGROUND)
