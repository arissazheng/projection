"""Build a static Room Explorer site from the shared room catalog."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from .bundled_rooms import BUNDLED_ROOMS, ROOM_PREVIEW, is_ply
from .scene_format import OBJECT_BACKGROUND, OBJECT_BACKGROUND_FILLED


ROOT = Path(__file__).resolve().parent.parent
PLAYER = ROOT / 'sites' / 'room-explorer-play'
REPORT = ROOT / 'sites' / 'room-explorer-report' / 'dist'
ROOM_SLUGS = {'db0e02db-3c9c-44a5-b748-97b58b11f1eb': 'kitchen-living-room'}


def room_assets():
    scenes = []
    files = {}
    for room_id, (folder, title) in BUNDLED_ROOMS.items():
        source = ROOT / 'examples' / folder
        slug = ROOM_SLUGS.get(room_id, room_id)
        url = f'room/{slug}'
        objects = source / 'objects'
        manifest_path = objects / 'objects.json'
        scene = {'id': slug, 'title': title, 'url': url, 'state': 'ready',
                 'objects': manifest_path.is_file()}
        files[f'{url}/settings.json'] = source / 'settings.json'
        if (source / ROOM_PREVIEW).is_file():
            scene['preview'] = f'{url}/{ROOM_PREVIEW}'
            files[scene['preview']] = source / ROOM_PREVIEW

        if scene['objects']:
            files[f'{url}/objects/objects.json'] = manifest_path
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            for item in manifest['objects']:
                name = item['ply']
                if Path(name).name != name or not name.endswith('.ply'):
                    raise ValueError(f'Invalid object filename in {manifest_path}: {name}')
                files[f'{url}/objects/{name}'] = objects / name
            background = objects / OBJECT_BACKGROUND_FILLED
            if not background.is_file():
                background = objects / OBJECT_BACKGROUND
            files[f'{url}/objects/{OBJECT_BACKGROUND}'] = background
        else:
            files[f'{url}/scene.ply'] = source / 'scene.ply'
        scenes.append(scene)
    return scenes, files


def build(output: Path, tools: Path, fetch_lfs: bool, player_only: bool) -> None:
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Choose an empty output directory: {output}')
    scenes, files = room_assets()
    models = [source for source in files.values() if source.suffix == '.ply']
    if fetch_lfs:
        include = ','.join(path.relative_to(ROOT).as_posix() for path in models)
        subprocess.run(['git', 'lfs', 'pull', f'--include={include}', '--exclude='], cwd=ROOT, check=True)
    for path in models:
        if not is_ply(path):
            raise ValueError(f'Room model is missing or is a Git LFS pointer: {path}')
    for scene in scenes:
        prefix = f"{scene['url']}/"
        size = sum(source.stat().st_size for target, source in files.items()
                   if target.startswith(prefix) and source.suffix == '.ply')
        scene['modelSize'] = round(size / 1_000_000)

    if not player_only:
        shutil.copytree(REPORT, output, dirs_exist_ok=True, ignore=shutil.ignore_patterns('.gitattributes'))
        index = output / 'index.html'
        report = index.read_text(encoding='utf-8')
        index.write_text(report.replace('https://arissazheng.github.io/projection/play/', 'play/'),
                         encoding='utf-8')
        output = output / 'play'
    build_player(output, tools, scenes, files)


def build_player(output: Path, tools: Path, scenes: list[dict], files: dict[str, Path]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / 'web', output / 'viewer', ignore=shutil.ignore_patterns('index.html', 'styles.css'))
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
    shutil.copy2(mediapipe / 'package' / 'vision_bundle.mjs', tracker)
    shutil.copy2(mediapipe / 'package' / 'package.json', tracker)
    shutil.copy2(mediapipe / 'hand_landmarker.task', tracker)

    for target, source in files.items():
        path = output / target
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, path)
    (output / 'rooms.json').write_text(json.dumps(scenes, indent=2) + '\n', encoding='utf-8')
    html = (ROOT / 'web' / 'index.html').read_text(encoding='utf-8')
    start = html.index('    <section id="landing"')
    end = html.index('    <section id="stage"', start)
    landing = (PLAYER / 'landing.html').read_text(encoding='utf-8')
    html = html[:start] + landing.rstrip() + '\n\n' + html[end:]
    html = html.replace('<base href="/">', '<base href="./" data-static>')
    html = html.replace('family=DotGothic16&family=Pixelify+Sans:wght@500;700',
                        'family=Geist:wght@400;500;600;650;700&family=Instrument+Serif')
    html = html.replace('#1f7f80', '#151614')
    (output / 'index.html').write_text(html, encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Empty directory for the generated static site')
    parser.add_argument('--tools', type=Path, default=ROOT / '.room-explorer' / 'tools',
                        help='Viewer dependency directory from setup-viewer.sh')
    parser.add_argument('--fetch-lfs', action='store_true', help='Download the shared room models through Git LFS')
    parser.add_argument('--player-only', action='store_true', help='Export the player without the project report')
    args = parser.parse_args()
    build(args.output, args.tools, args.fetch_lfs, args.player_only)


if __name__ == '__main__':
    main()
