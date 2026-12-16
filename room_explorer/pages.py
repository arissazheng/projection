"""Build the Room Explorer report and a static player for all shared rooms."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .bundled_rooms import (BUNDLED_ROOMS, CAPTURE_FILE, OBJECT_MANIFEST, ROOM_PREVIEW, SCENE_MODEL,
                            SCENE_SETTINGS, is_ply, object_background, object_names)
from .site_shell import render_shell


ROOT = Path(__file__).resolve().parent.parent
PLAYER = ROOT / 'sites' / 'room-explorer-play'
REPORT = ROOT / 'sites' / 'room-explorer-report' / 'dist'
COMPRESSOR = ROOT / 'node_modules' / '.bin' / 'splat-transform'
PAGES_SIZE_LIMIT = 1_000_000_000


@dataclass
class RoomExport:
    entry: dict
    files: dict[str, Path]
    model: Path
    model_url: str


def room_exports() -> list[RoomExport]:
    rooms = []
    for room_id, bundle in BUNDLED_ROOMS.items():
        source = ROOT / 'examples' / bundle.folder
        slug = bundle.slug or room_id
        url = f'room/{slug}'
        objects = source / 'objects'
        manifest = objects / OBJECT_MANIFEST
        entry = {'id': slug, 'title': bundle.title, 'url': url, 'state': 'ready', 'objects': manifest.is_file()}
        if slug != room_id:
            entry['aliases'] = [room_id]
        files = {SCENE_SETTINGS: source / SCENE_SETTINGS}
        for key, name in [('preview', ROOM_PREVIEW), ('capture', CAPTURE_FILE)]:
            if (source / name).is_file():
                files[name] = source / name
                entry[key] = f'{url}/{name}'

        if entry['objects']:
            files[f'objects/{OBJECT_MANIFEST}'] = manifest
            files.update({f'objects/{name}': objects / name for name in object_names(manifest)})
            model = object_background(objects, Path.is_file)
            if model is None:
                raise ValueError(f'Missing background for {bundle.title}.')
            model_url = 'objects/scene_without_objects.compressed.ply'
        else:
            model = source / SCENE_MODEL
            model_url = 'scene.compressed.ply'
        entry['model'] = model_url
        rooms.append(RoomExport(entry, files, model, model_url))
    return rooms


def prepare_models(rooms: list[RoomExport], fetch_lfs: bool) -> None:
    models = {room.model for room in rooms}
    models.update(path for room in rooms for path in room.files.values() if path.suffix == '.ply')
    if fetch_lfs:
        include = ','.join(path.relative_to(ROOT).as_posix() for path in sorted(models))
        subprocess.run(['git', 'lfs', 'pull', f'--include={include}', '--exclude='], cwd=ROOT, check=True)
    for path in sorted(models):
        if not is_ply(path):
            raise ValueError(f'Room model is missing or is a Git LFS pointer: {path}')


def copy_dependencies(output: Path, tools: Path) -> None:
    shutil.copytree(ROOT / 'web', output / 'viewer',
                    ignore=shutil.ignore_patterns('*.html', 'styles.css'))
    shutil.copy2(PLAYER / 'player.css', output / 'viewer' / 'styles.css')
    supersplat = tools / 'supersplat' / 'package'
    viewer = output / 'splat-viewer'
    shutil.copytree(supersplat / 'public', viewer)
    for notice in ('LICENSE', 'THIRD_PARTY_NOTICES.md'):
        shutil.copy2(supersplat / notice, viewer)
    tracker = output / 'hand-tracker'
    tracker.mkdir()
    mediapipe = tools / 'mediapipe'
    shutil.copytree(mediapipe / 'package' / 'wasm', tracker / 'wasm')
    for name in ('vision_bundle.mjs', 'package.json'):
        shutil.copy2(mediapipe / 'package' / name, tracker)
    shutil.copy2(mediapipe / 'hand_landmarker.task', tracker)


def build_player(output: Path, tools: Path, rooms: list[RoomExport], compressor: Path) -> None:
    copy_dependencies(output, tools)
    for room in rooms:
        destination = output / room.entry['url']
        for name, source in room.files.items():
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, path)
        model = destination / room.model_url
        model.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(compressor), str(room.model), str(model)], check=True)
        size = model.stat().st_size + sum(path.stat().st_size for path in room.files.values() if path.suffix == '.ply')
        room.entry['modelSize'] = max(1, round(size / 1_000_000))
    (output / 'rooms.json').write_text(json.dumps([room.entry for room in rooms], indent=2) + '\n', encoding='utf-8')
    (output / 'index.html').write_text(render_shell(ROOT / 'web', PLAYER / 'landing.html'), encoding='utf-8')


def build(output: Path, tools: Path, fetch_lfs: bool, player_only: bool, compressor: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Choose an empty output directory: {output}')
    if not compressor.is_file():
        raise ValueError('Run npm ci to install the static room asset compressor.')
    rooms = room_exports()
    prepare_models(rooms, fetch_lfs)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.pages-') as temporary:
        stage = Path(temporary) / 'site'
        if player_only:
            build_player(stage, tools, rooms, compressor)
        else:
            shutil.copytree(REPORT, stage, ignore=shutil.ignore_patterns('.gitattributes'))
            build_player(stage / 'play', tools, rooms, compressor)
        size = sum(path.stat().st_size for path in stage.rglob('*') if path.is_file())
        if size > PAGES_SIZE_LIMIT:
            raise ValueError(f'The {size:,}-byte site exceeds the GitHub Pages size limit.')
        stage.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Empty directory for the generated static site')
    parser.add_argument('--tools', type=Path, default=ROOT / '.room-explorer' / 'tools',
                        help='Viewer dependency directory from setup-viewer.sh')
    parser.add_argument('--fetch-lfs', action='store_true', help='Download the shared room models through Git LFS')
    parser.add_argument('--player-only', action='store_true', help='Export the player without the project report')
    parser.add_argument('--compressor', type=Path, default=COMPRESSOR, help='Path to the PlayCanvas splat-transform CLI')
    args = parser.parse_args()
    build(args.output.resolve(), args.tools.resolve(), args.fetch_lfs, args.player_only, args.compressor.resolve())


if __name__ == '__main__':
    main()
