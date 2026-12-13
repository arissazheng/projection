"""Serve the local room importer and walkthrough library."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

from flask import Flask, abort, jsonify, redirect, request, send_from_directory, url_for

from .reconstruction import (DEFAULT_STEPS, REPO, TOOLS, VIDEO_EXTENSIONS, WORKSPACE, input_kind, reconstruct,
                             reconstruct_with_clips, save_frames)
from .scene_format import OBJECT_BACKGROUND, OBJECT_BACKGROUND_CLEAN, OBJECT_BACKGROUND_FILLED, write_viewer_settings


JOBS = WORKSPACE / 'scenes'
# Prepared frames of a build, one folder per capture, kept so clips can be added later.
FRAMES = 'frames'
RECORDINGS = WORKSPACE / 'recordings'
RECORDING_FILES = {'screen.webm', 'screen.mp4', 'webcam.webm', 'webcam.mp4', 'events.jsonl', 'session.json'}
VIEWER = REPO / 'web'
SUPERSPLAT = TOOLS / 'supersplat' / 'package' / 'public'
MEDIAPIPE = TOOLS / 'mediapipe'
EXAMPLES = REPO / 'examples'
BUNDLED_ROOMS = {
    '1d9ba403-8a8c-408e-8708-a0cc6f378343': ('andys_kitchen', "Andy's Kitchen"),
    'room1': ('jimmy_segmentation_test', 'Jimmy segmentation test'),
    'kitchen-interactive': ('andys_kitchen_interactive', "Andy's Kitchen · Interactive"),
}
LOG = logging.getLogger(__name__)
ACTIVE_STATES = {'queued', 'preparing', 'features', 'matching', 'alignment', 'training'}


def is_ply(path: Path) -> bool:
    try:
        with path.open('rb') as model:
            return model.readline(5).strip() == b'ply'
    except FileNotFoundError:
        return False


def object_scene_available(scene: Path) -> bool:
    objects = scene / 'objects'
    return (objects / 'objects.json').is_file() and is_ply(objects / OBJECT_BACKGROUND)


def bundled_result(scene_id: str) -> Path | None:
    if scene_id in BUNDLED_ROOMS:
        result = EXAMPLES / BUNDLED_ROOMS[scene_id][0]
        if (result / 'settings.json').is_file() and (
            is_ply(result / 'scene.ply') or object_scene_available(result)
        ):
            return result
    return None


def room_result(scene_id: str) -> Path:
    if result := bundled_result(scene_id):
        return result
    try:
        return JOBS / str(UUID(scene_id)) / 'result'
    except ValueError:
        abort(404)


def create_scene(title: str) -> tuple[Path, dict]:
    scene = JOBS / str(uuid4())
    scene.mkdir(parents=True)
    return scene, {'id': scene.name, 'title': title, 'createdAt': datetime.now(timezone.utc).isoformat()}


def write_status(scene: Path, status: dict) -> None:
    temporary = scene / 'status.tmp'
    temporary.write_text(json.dumps(status), encoding='utf-8')
    temporary.replace(scene / 'status.json')


def publish_scene(scene: Path, base: dict, result: Path, camera: dict, registered: int, count: int) -> None:
    write_viewer_settings(result, camera)
    result.rename(scene / 'result')
    write_status(scene, {**base, 'state': 'ready', 'message': f'{registered} of {count} views aligned',
                         'registered': registered, 'views': count})


def import_scene(source: Path) -> str:
    """Register a portable room export in the local scene library."""
    source = source.resolve()
    model = source / 'scene.ply'
    settings = source / 'settings.json'
    if not is_ply(model) or not settings.is_file():
        raise ValueError('Choose an export folder containing scene.ply and settings.json.')
    if not isinstance(json.loads(settings.read_text(encoding='utf-8')), dict):
        raise ValueError('settings.json must contain an object.')

    objects = source / 'objects'
    manifest = objects / 'objects.json'
    files = []
    if manifest.is_file():
        try:
            entries = json.loads(manifest.read_text(encoding='utf-8'))['objects']
            names = [entry['ply'] for entry in entries]
        except (KeyError, TypeError) as error:
            raise ValueError('objects.json must list the PLY file for each object.') from error
        for extra in (OBJECT_BACKGROUND_FILLED, OBJECT_BACKGROUND_CLEAN):
            if (objects / extra).exists():
                names.append(extra)
        for name in [OBJECT_BACKGROUND, *names]:
            if not isinstance(name, str) or Path(name).name != name or not name.endswith('.ply'):
                raise ValueError('Object filenames must be PLY files inside the objects folder.')
            if not is_ply(objects / name):
                raise ValueError(f'Missing or invalid object asset: {name}')
            files.append(objects / name)

    JOBS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=JOBS, prefix='.import-') as temporary:
        result = Path(temporary) / 'result'
        result.mkdir()
        shutil.copy2(model, result)
        shutil.copy2(settings, result)
        if files:
            destination = result / 'objects'
            destination.mkdir()
            shutil.copy2(manifest, destination)
            for path in files:
                shutil.copy2(path, destination)
        scene, base = create_scene(source.name)
        result.rename(scene / 'result')
        write_status(scene, {**base, 'state': 'ready', 'message': 'Imported room'})
    return scene.name


def run_scene(scene: Path, base: dict, paths: list[Path], steps: int,
              clips: list[Path] | None = None, source: Path | list[Path] | None = None) -> None:
    """Build a room from an upload, or, with clips, rebuild an existing room from its source plus the clips."""
    def report(state: str, message: str) -> None:
        write_status(scene, {**base, 'state': state, 'message': message})

    try:
        with TemporaryDirectory(dir=scene) as workspace:
            work = Path(workspace)
            result = work / 'result'
            if clips:
                kind = 'captures'
                camera, registered, count = reconstruct_with_clips(
                    source, clips, work / 'dataset', result, steps, report)
            else:
                kind = input_kind(paths)
                camera, registered, count = reconstruct(paths, work / 'dataset', result, steps, report)
            publish_scene(scene, base, result, camera, registered, count)
            # Keep the frames so more clips can be added to this room later.
            try:
                save_frames(work / 'dataset', kind, scene / FRAMES)
            except OSError:
                LOG.exception('Could not keep the frames of %s', scene.name)
    except ValueError as error:
        report('failed', str(error))
    except Exception:
        LOG.exception('Room reconstruction failed')
        report('failed', 'Reconstruction stopped unexpectedly. See the terminal for details.')


def create_app(steps: int) -> Flask:
    app = Flask(__name__, static_folder=str(VIEWER), static_url_path='/viewer')
    app.config.update(MAX_CONTENT_LENGTH=1024**3, TRUSTED_HOSTS=['localhost', '127.0.0.1'])
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='room-reconstruction')
    active: set[str] = set()
    # Jobs still marked as running belong to an earlier server process that was stopped. Record them
    # as failed on disk, so nothing (follow-branch.sh included) mistakes them for live imports.
    for path in JOBS.glob('*/status.json'):
        try:
            status = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if status.get('state') in ACTIVE_STATES:
            status.update(state='failed', message='Processing was interrupted. Import the capture again.')
            write_status(path.parent, status)

    @app.after_request
    def revalidate_app_code(response):
        # Reloading the page always picks up edited app code; large scene files keep normal caching.
        if request.path.endswith(('.js', '.mjs', '.css', '.html')) or request.path == '/' \
                or request.path.startswith('/room/') and '.' not in request.path.rsplit('/', 1)[-1]:
            response.headers['Cache-Control'] = 'no-cache'
        return response

    def scene_status(scene: Path) -> dict:
        status = json.loads((scene / 'status.json').read_text(encoding='utf-8'))
        if scene.name in BUNDLED_ROOMS:
            status['title'] = BUNDLED_ROOMS[scene.name][1]
        if status['state'] in ACTIVE_STATES and scene.name not in active:
            status.update(state='failed', message='Processing was interrupted. Import the capture again.')
        if status['state'] == 'ready':
            status['url'] = url_for('open_scene', scene_id=scene.name)
            if scene.name not in BUNDLED_ROOMS:
                status['canAddClips'] = True
                status['hasFrames'] = (scene / FRAMES).is_dir()
            if object_scene_available(scene / 'result'):
                status['objects'] = True
        return status

    @app.get('/')
    def home():
        return send_from_directory(VIEWER, 'index.html')

    @app.get('/api/scenes')
    def list_scenes():
        JOBS.mkdir(parents=True, exist_ok=True)
        bundled = {
            scene_id: result for scene_id in BUNDLED_ROOMS if (result := bundled_result(scene_id))
        }
        scenes = [
            scene_status(path.parent) for path in JOBS.glob('*/status.json')
            if path.parent.name not in bundled
        ]
        scenes.sort(key=lambda status: status['createdAt'], reverse=True)
        for scene_id, result in bundled.items():
            scenes.append({
                'id': scene_id, 'title': BUNDLED_ROOMS[scene_id][1], 'state': 'ready',
                'url': url_for('open_scene', scene_id=scene_id),
                'objects': object_scene_available(result),
            })
        return jsonify(scenes)

    def same_origin() -> None:
        origin = request.headers.get('Origin')
        if origin and origin != request.host_url.rstrip('/'):
            abort(403)

    def submit(scene: Path, base: dict, uploads: list, build) -> None:
        """Save (file, name) uploads into the scene, then queue build(saved_paths)."""
        # Only this job owns its upload directory. Clean it up after processing.
        intake = TemporaryDirectory(dir=scene, prefix='upload-')
        try:
            saved = []
            for index, (upload, filename) in enumerate(uploads, start=1):
                path = Path(intake.name) / f'{index:05d}{Path(filename).suffix.lower()}'
                upload.save(path)
                saved.append(path)
            active.add(scene.name)
            write_status(scene, {**base, 'state': 'queued', 'message': 'Waiting to reconstruct…'})
            task = worker.submit(build, saved)
        except Exception:
            active.discard(scene.name)
            intake.cleanup()
            raise

        def finish(_):
            active.discard(scene.name)
            intake.cleanup()

        task.add_done_callback(finish)

    @app.post('/api/scenes')
    def upload_scene():
        same_origin()
        uploads = request.files.getlist('files')
        filenames = [Path(upload.filename or '').name for upload in uploads]
        try:
            kind = input_kind(filenames)
        except ValueError as error:
            return jsonify(error=str(error)), 400
        title = request.form.get('title', '').strip()
        if not title:
            title = Path(filenames[0]).stem if kind == 'video' else 'Room photos'
        scene, base = create_scene(title[:80])
        submit(scene, base, list(zip(uploads, filenames)), lambda paths: run_scene(scene, base, paths, steps))
        return jsonify(scene_status(scene)), 202

    @app.post('/api/scenes/<scene_id>/clips')
    def add_clips(scene_id):
        """Rebuild an existing room with added video clips, as a new room next to the original."""
        same_origin()
        try:
            original = JOBS / str(UUID(scene_id))
        except ValueError:
            abort(404)
        if not (original / 'status.json').is_file() or scene_id in BUNDLED_ROOMS:
            abort(404)
        status = json.loads((original / 'status.json').read_text(encoding='utf-8'))
        if status.get('state') != 'ready':
            return jsonify(error='Wait until this room has finished building.'), 400

        clips = request.files.getlist('files')
        clip_names = [Path(upload.filename or '').name for upload in clips]
        if not clips or any(Path(name).suffix.lower() not in VIDEO_EXTENSIONS for name in clip_names):
            return jsonify(error='Choose one or more video clips to add.'), 400
        sources = [upload for upload in request.files.getlist('source') if upload.filename]
        source_names = [Path(upload.filename).name for upload in sources]
        saved_frames = original / FRAMES
        if not saved_frames.is_dir():
            if not sources:
                return jsonify(error='This room was built before frames were kept. '
                                     'Add its original video as well.'), 400
            try:
                input_kind(source_names)
            except ValueError as error:
                return jsonify(error=f'Original capture: {error}'), 400
        else:
            sources, source_names = [], []

        added = len(clips)
        title = request.form.get('title', '').strip() or \
            f"{status['title']} + {added} clip{'s' if added > 1 else ''}"
        scene, base = create_scene(title[:80])
        base['addedTo'] = original.name
        if sources:
            # The original upload comes first, then the clips, in one upload folder.
            uploads = list(zip(sources, source_names)) + list(zip(clips, clip_names))

            def build(paths):
                run_scene(scene, base, [], steps, clips=paths[len(sources):], source=paths[:len(sources)])
        else:
            uploads = list(zip(clips, clip_names))

            def build(paths):
                run_scene(scene, base, [], steps, clips=paths, source=saved_frames)
        submit(scene, base, uploads, build)
        return jsonify(scene_status(scene)), 202

    @app.post('/api/recordings')
    def create_recording():
        same_origin()
        recording_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:6]}"
        (RECORDINGS / recording_id).mkdir(parents=True)
        return jsonify(id=recording_id), 201

    @app.put('/api/recordings/<recording_id>/<filename>')
    def save_recording_file(recording_id, filename):
        same_origin()
        folder = RECORDINGS / recording_id
        if filename not in RECORDING_FILES or folder.parent != RECORDINGS or not folder.is_dir():
            abort(404)
        temporary = folder / f'.{filename}.part'
        with temporary.open('wb') as out:
            shutil.copyfileobj(request.stream, out, length=1 << 20)
        temporary.replace(folder / filename)
        LOG.info('Saved recording %s', folder / filename)
        return jsonify(path=str(folder / filename)), 201

    @app.errorhandler(413)
    def upload_too_large(_):
        return jsonify(error='Choose a capture smaller than 1 GB.'), 413

    @app.get('/room/<scene_id>')
    def open_scene(scene_id):
        scene = room_result(scene_id)
        if not (is_ply(scene / 'scene.ply') or object_scene_available(scene)):
            abort(404)
        return home()

    @app.get('/room/<scene_id>/<filename>')
    def room_files(scene_id, filename):
        if filename not in {'scene.ply', 'settings.json'}:
            abort(404)
        return send_from_directory(room_result(scene_id), filename)

    @app.get('/room/<scene_id>/objects/<filename>')
    def room_object_files(scene_id, filename):
        if filename != 'objects.json' and not filename.endswith('.ply'):
            abort(404)
        objects = room_result(scene_id) / 'objects'
        # Prefer the cleaned background (room_explorer.clean_objects), then the hole-filled one
        # (room_explorer.fill_holes), when they have been made.
        if filename == OBJECT_BACKGROUND:
            for better in (OBJECT_BACKGROUND_CLEAN, OBJECT_BACKGROUND_FILLED):
                if is_ply(objects / better):
                    filename = better
                    break
        return send_from_directory(objects, filename)

    @app.get('/splat-viewer/<path:filename>')
    def viewer_files(filename):
        if filename == 'index.html':
            # Bookmarks from the standalone viewer still open the same room.
            content = request.args.get('content', '')
            if content.startswith('/room/') and content.endswith('/scene.ply'):
                try:
                    scene_id = UUID(content.removeprefix('/room/').removesuffix('/scene.ply'))
                except ValueError:
                    abort(404)
                return redirect(url_for('open_scene', scene_id=scene_id))
        return send_from_directory(SUPERSPLAT, filename)

    @app.get('/hand-tracker/<path:filename>')
    def hand_tracker_files(filename):
        models = {'hand_landmarker.task', 'pose_landmarker_lite.task'}
        folder = MEDIAPIPE if filename in models else MEDIAPIPE / 'package'
        return send_from_directory(folder, filename)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8181)
    parser.add_argument('--steps', type=int, default=DEFAULT_STEPS, help='Brush training steps per import')
    parser.add_argument('--import-scene', type=Path, help='Add an exported room to the library and exit')
    args = parser.parse_args()
    if args.import_scene:
        try:
            scene_id = import_scene(args.import_scene)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(f'Room added. Open http://127.0.0.1:{args.port}/room/{scene_id} when the viewer is running.')
        return
    if args.steps < 1:
        parser.error('--steps must be positive')
    if not (SUPERSPLAT / 'index.js').is_file():
        parser.error('Run bash setup.sh to install the browser viewer.')
    logging.basicConfig(level=logging.INFO)
    create_app(args.steps).run(host='127.0.0.1', port=args.port, use_reloader=False)


if __name__ == '__main__':
    main()
