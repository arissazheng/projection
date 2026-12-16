"""Reconstruct a room from one video or a set of overlapping photos."""

from __future__ import annotations

import logging
import math
import os
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

import imageio_ffmpeg
import numpy as np
import pycolmap
from PIL import Image, ImageOps

from .capture_quality import assess, summary, write_capture

REPO = Path(__file__).resolve().parent.parent
WORKSPACE = REPO / '.room-explorer'
TOOLS = WORKSPACE / 'tools'
VIDEO_EXTENSIONS = {'.mov', '.mp4', '.m4v', '.avi', '.mkv', '.webm'}
PHOTO_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.heic', '.heif', '.tif', '.tiff'}
MIN_VIEWS = 12
MAX_PHOTOS = 500
FRAME_SIZE = 1280
TRAINING_IMAGE_SIZE = 960
BRUSH_HEADER_BYTES = 16_387
VIDEO_FRAME_LIMIT = 160
# Frames kept from each clip added to an existing room. Clips are close-ups of a few areas,
# so fewer frames each keep exhaustive matching across all captures affordable.
CLIP_FRAME_LIMIT = 60
DEFAULT_STEPS = 5000
COLMAP_THREADS = min(8, os.cpu_count() or 1)
# Decode this many candidate frames per kept frame, then keep the sharpest of each group.
FRAME_OVERSAMPLE = 3
SEQUENTIAL_OVERLAP = 15
# Accept a camera model without further work once it places this share of the frames.
GOOD_ALIGNMENT = 0.7
# 'global' tries GLOMAP first and falls back to incremental mapping; 'incremental' skips GLOMAP.
MAPPER = os.environ.get('WALKTHROUGH_MAPPER', 'global')
ProgressCallback = Callable[[str, str], None]
LOG = logging.getLogger(__name__)


@contextmanager
def timed(stage: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        LOG.info('timing %s: %.1fs', stage, time.perf_counter() - start)


def sharpness(path: Path) -> float:
    """Variance of the Laplacian on a small grayscale copy. Higher is sharper."""
    with Image.open(path) as image:
        gray = ImageOps.grayscale(image)
        gray.thumbnail((480, 480))
        g = np.asarray(gray, dtype=np.float32)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def input_kind(paths: list[str] | list[Path]) -> str:
    extensions = [Path(path).suffix.lower() for path in paths]
    if len(extensions) == 1 and extensions[0] in VIDEO_EXTENSIONS:
        return 'video'
    if MIN_VIEWS <= len(extensions) <= MAX_PHOTOS and all(ext in PHOTO_EXTENSIONS for ext in extensions):
        return 'photos'
    raise ValueError(f'Select one video or {MIN_VIEWS}–{MAX_PHOTOS} overlapping photos of the same room.')


def brush_binary() -> str:
    if override := os.environ.get('BRUSH_BIN'):
        path = Path(override).expanduser().resolve()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
        raise ValueError('BRUSH_BIN must point to an executable Brush 0.3.0 binary.')
    for path in TOOLS.glob('brush/*/brush_app'):
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    if path := shutil.which('brush_app'):
        return str(Path(path).resolve())
    raise ValueError('Brush 0.3.0 is missing. Run setup.sh or set BRUSH_BIN.')


def _extract_video_frames(video: Path, output: Path, limit: int = VIDEO_FRAME_LIMIT) -> None:
    frames = imageio_ffmpeg.read_frames(str(video))
    try:
        duration = float(next(frames).get('duration') or 0)
    except (OSError, RuntimeError, StopIteration) as error:
        raise ValueError('Could not decode the video. Try exporting it as a MOV or MP4 file.') from error
    finally:
        frames.close()
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Could not determine the video duration.')

    # Decode FRAME_OVERSAMPLE candidates per kept frame and keep the sharpest of each
    # consecutive group: same even coverage of the video, far fewer motion-blurred frames.
    sample_rate = min(6, limit / duration)
    candidates = output.parent / f'{output.name}-candidates'
    candidates.mkdir()
    limit *= FRAME_OVERSAMPLE
    filters = (f'fps={sample_rate * FRAME_OVERSAMPLE:.8f},'
               f'scale={FRAME_SIZE}:{FRAME_SIZE}:force_original_aspect_ratio=decrease')
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-nostdin',
        '-i', str(video), '-map', '0:v:0', '-vf', filters, '-frames:v', str(limit),
        '-q:v', '2', str(candidates / '%05d.jpg'),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        LOG.error('FFmpeg: %s', result.stderr.strip())
        raise ValueError('Could not extract frames from the video. Try exporting it as a MOV or MP4 file.')

    frames = sorted(candidates.glob('*.jpg'))
    for index, start in enumerate(range(0, len(frames), FRAME_OVERSAMPLE), start=1):
        best = max(frames[start:start + FRAME_OVERSAMPLE], key=sharpness)
        best.replace(output / f'{index:05d}.jpg')
    shutil.rmtree(candidates)


def _prepare_photos(paths: list[Path], output: Path) -> None:
    if any(path.suffix.lower() in {'.heic', '.heif'} for path in paths):
        from pillow_heif import register_heif_opener

        register_heif_opener()
    for index, path in enumerate(paths, start=1):
        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert('RGB')
                image.thumbnail((FRAME_SIZE, FRAME_SIZE), Image.Resampling.LANCZOS)
                image.save(output / f'{index:05d}.jpg', quality=93, exif=image.getexif())
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            raise ValueError(f'Could not open photo {index}. Try exporting it as a JPEG.') from error


def prepare_images(paths: list[Path], kind: str, output: Path) -> int:
    output.mkdir()
    if kind == 'video':
        _extract_video_frames(paths[0], output)
    else:
        _prepare_photos(paths, output)
    count = sum(1 for _ in output.glob('*.jpg'))
    if count < MIN_VIEWS:
        raise ValueError(f'Only {count} usable frames. Record a longer video while moving through the room.')
    return count


def align_images(dataset: Path, images: Path, kind: str, count: int,
                 report: ProgressCallback) -> pycolmap.Reconstruction:
    database = dataset / 'features.db'
    maps = dataset / 'maps'
    maps.mkdir()
    extraction = pycolmap.FeatureExtractionOptions(num_threads=COLMAP_THREADS)
    extraction.sift.max_num_features = 4096
    matching = pycolmap.FeatureMatchingOptions(num_threads=COLMAP_THREADS)
    # The pycolmap-cuda12 build (installed by setup.sh --cuda) runs SIFT and matching on the GPU.
    device = pycolmap.Device.cuda if getattr(pycolmap, 'has_cuda', False) else pycolmap.Device.cpu

    report('features', f'Finding visual features in {count} images…')
    if kind == 'video':
        camera_mode = pycolmap.CameraMode.SINGLE
    elif kind == 'captures' and all(folder.name.endswith('-video') for folder in images.iterdir()):
        # One camera per video: clips may be filmed in another orientation or zoom.
        camera_mode = pycolmap.CameraMode.PER_FOLDER
    else:
        camera_mode = pycolmap.CameraMode.AUTO
    with timed('features'):
        pycolmap.extract_features(database, images, camera_mode=camera_mode,
                                  extraction_options=extraction, device=device)

    def largest(models: dict) -> pycolmap.Reconstruction | None:
        return max(models.values(), default=None, key=lambda model: model.num_reg_images())

    def better(a, b):
        if a is None:
            return b
        if b is None:
            return a
        return b if b.num_reg_images() > a.num_reg_images() else a

    def good(model) -> bool:
        return model is not None and model.num_reg_images() >= count * GOOD_ALIGNMENT

    attempts = iter(range(1, 100))

    def map_global() -> pycolmap.Reconstruction | None:
        # GLOMAP solves all camera rotations and positions at once instead of adding
        # images one by one and re-solving after each batch. It is usually several
        # times faster on short captures.
        report('alignment', 'Estimating where each image was taken…')
        options = pycolmap.GlobalPipelineOptions(num_threads=COLMAP_THREADS)
        out = maps / f'global-{next(attempts)}'
        out.mkdir()
        try:
            with timed('alignment (global)'):
                model = largest(pycolmap.global_mapping(database, images, out, options=options))
        except Exception:  # noqa: BLE001 - fall back to incremental mapping on any solver failure
            LOG.exception('Global mapping failed; falling back to incremental mapping.')
            return None
        LOG.info('global mapping registered %d of %d images', model.num_reg_images() if model else 0, count)
        return model

    def map_incremental() -> pycolmap.Reconstruction | None:
        report('alignment', 'Estimating where each image was taken…')
        # COLMAP's default adjustment schedule. Re-solving less often was faster but
        # placed only 77 of 160 frames on a capture the defaults align almost fully.
        options = pycolmap.IncrementalPipelineOptions(num_threads=COLMAP_THREADS)
        out = maps / f'incremental-{next(attempts)}'
        out.mkdir()
        with timed('alignment (incremental)'):
            model = largest(pycolmap.incremental_mapping(database, images, out, options=options))
        LOG.info('incremental mapping registered %d of %d images', model.num_reg_images() if model else 0, count)
        return model

    def map_views() -> pycolmap.Reconstruction | None:
        model = map_global() if MAPPER == 'global' else None
        if not good(model):
            model = better(model, map_incremental())
        return model

    report('matching', 'Matching overlapping images…')
    if kind == 'video':
        with timed('matching (sequential)'):
            pairing = pycolmap.SequentialPairingOptions(overlap=SEQUENTIAL_OVERLAP)
            pycolmap.match_sequential(database, matching, pairing, device=device)
        model = map_views()
        if not good(model):
            report('matching', 'Looking for additional overlapping views…')
            # Pairs matched above are already in the database and are skipped here.
            with timed('matching (exhaustive)'):
                pycolmap.match_exhaustive(database, matching, device=device)
            model = better(model, map_views())
    elif kind == 'captures':
        # Sequential matching links frames within each video. Exhaustive matching is what
        # ties the added clips to the frames of the original capture.
        with timed('matching (sequential)'):
            pairing = pycolmap.SequentialPairingOptions(overlap=SEQUENTIAL_OVERLAP)
            pycolmap.match_sequential(database, matching, pairing, device=device)
        report('matching', 'Matching the added clips to the rest of the room…')
        with timed('matching (exhaustive)'):
            pycolmap.match_exhaustive(database, matching, device=device)
        model = map_views()
    else:
        with timed('matching (exhaustive)'):
            pycolmap.match_exhaustive(database, matching, device=device)
        model = map_views()

    registered = model.num_reg_images() if model is not None else 0
    if model is None or registered < max(MIN_VIEWS, math.ceil(count * 0.5)):
        raise ValueError(f'COLMAP aligned {registered} of {count} images into one scene. Capture more overlapping '
                         'views while physically moving the camera, and keep the room still and well lit.')
    return model


def orient_model(model: pycolmap.Reconstruction) -> dict:
    """Level the scene and choose a well-supported camera near the start of the capture."""
    cameras = sorted((model.image(image_id) for image_id in model.reg_image_ids()), key=lambda image: image.name)
    poses = [image.cam_from_world().inverse() for image in cameras]
    rotations = np.array([pose.rotation.matrix() for pose in poses])
    start = poses[0].translation
    # COLMAP's camera axes point right, down and forward. The PLY keeps this
    # leveled world frame. SuperSplat flips PLY x and y when it loads the asset.
    down = np.median(rotations[:, :, 1], axis=0)
    if np.linalg.norm(down) < 0.1:
        down = rotations[0, :, 1]
    down /= np.linalg.norm(down)
    forward = rotations[0, :, 2] - down * np.dot(rotations[0, :, 2], down)
    if np.linalg.norm(forward) < 0.1:
        forward = np.cross(rotations[0, :, 0], down)
    forward /= np.linalg.norm(forward)
    rotation = np.stack((np.cross(down, forward), down, forward))
    distances = np.linalg.norm(np.array([pose.translation for pose in poses]) - start, axis=1)
    scale = 3.0 / max(float(np.percentile(distances, 90)), 1e-6)

    # Brush needs a spatially spread point cloud to initialize splat sizes.
    points = np.array([point.xyz for point in model.points3D.values()])
    if len(points):
        low, high = np.percentile(points, (5, 95), axis=0)
        extent = float(np.max(high - low)) * scale
    else:
        extent = 0.0
    if not math.isfinite(extent) or extent < 1e-3:
        raise ValueError('Camera alignment produced almost no usable depth. Move through the room while keeping '
                         'consecutive views overlapping.')

    model.transform(pycolmap.Sim3d(scale, pycolmap.Rotation3d(rotation), -scale * (rotation @ start)))

    candidates = range(max(1, len(cameras) // 8))
    index = max(candidates, key=lambda index: cameras[index].num_points3D)
    viewer_axes = np.array([-1.0, -1.0, 1.0])
    position = scale * (rotation @ (poses[index].translation - start)) * viewer_axes
    direction = (rotation @ rotations[index, :, 2]) * viewer_axes
    camera = model.camera(cameras[index].camera_id)
    focal_length = camera.calibration_matrix()[0, 0]
    fov = math.degrees(2 * math.atan(camera.width / (2 * focal_length)))
    return {'position': position.tolist(), 'target': (position + direction).tolist(), 'fov': min(90, max(30, fov))}


def prepare_training_data(model: pycolmap.Reconstruction, images: Path,
                          dataset: Path) -> tuple[Path, pycolmap.Reconstruction]:
    # Brush uses pinhole cameras and discovers COLMAP files recursively. Export
    # undistorted images and only the chosen model into a separate directory.
    sparse = dataset / 'registered'
    sparse.mkdir()
    model.write(sparse)
    training = dataset / 'undistorted'
    training.mkdir()
    options = pycolmap.UndistortCameraOptions(max_image_size=TRAINING_IMAGE_SIZE)
    pycolmap.undistort_images(training, sparse, images, undistort_options=options,
                             jpeg_quality=94, num_threads=COLMAP_THREADS)

    undistorted = pycolmap.Reconstruction(training / 'sparse')
    invalid_cameras = {
        camera_id for camera_id, camera in undistorted.cameras.items()
        if not all(math.isfinite(focal) and focal > 0 for focal in (camera.focal_length_x, camera.focal_length_y))
    }
    invalid_frames = {image.frame_id for image in undistorted.images.values() if image.camera_id in invalid_cameras}
    for frame_id in invalid_frames:
        undistorted.deregister_frame(frame_id)

    # Brush 0.3.0 reads a fixed-size header chunk. JPEG readers ignore padding after the end marker.
    for photo in (training / 'images').rglob('*.jpg'):
        missing = BRUSH_HEADER_BYTES - photo.stat().st_size
        if missing > 0:
            with photo.open('ab') as stream:
                stream.write(bytes(missing))
    return training, undistorted


def train_splat(brush: str, training_input: Path, output: Path, steps: int, registered: int, count: int,
                report: ProgressCallback) -> None:
    report('training', f'Training the 3D scene from {registered} of {count} images…')
    command = [
        brush, str(training_input.resolve()),
        '--total-steps', str(steps), '--export-every', str(steps),
        '--growth-stop-iter', str(int(steps * 0.85)), '--max-resolution', str(TRAINING_IMAGE_SIZE),
        '--refine-every', '150', '--growth-select-fraction', '0.16', '--max-splats', '600000', '--sh-degree', '2',
        '--export-path', str(output.resolve()), '--export-name', 'scene.ply',
    ]
    log_path = training_input.parent / 'brush.log'
    TOOLS.mkdir(exist_ok=True)
    with log_path.open('w') as log:
        result = subprocess.run(command, cwd=TOOLS, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode or not (output / 'scene.ply').is_file():
        details = log_path.read_text(encoding='utf-8', errors='replace')[-3000:]
        LOG.error('Brush log:\n%s', details)
        if 'No possible adapter available' in details:
            raise ValueError('Brush could not access the GPU. Start the server in a terminal with GPU access.')
        raise ValueError('Brush could not train the scene. Check the terminal for details.')


def capture_folder(index: int, kind: str) -> str:
    """Name of one capture's frame folder. Folders sort in capture order, so the first capture
    still provides the start camera, and the suffix records how its frames were made."""
    return f'{index:02d}-{kind}'


def prepare_captures(base: Path | list[Path], clips: list[Path], images: Path) -> int:
    """Lay out the frames of an existing room plus added clips, one folder per capture.

    base is either the saved frames folder of an earlier build or that room's original upload.
    """
    images.mkdir()
    if isinstance(base, Path):
        folders = sorted(folder for folder in base.iterdir() if folder.is_dir())
        if not folders:
            raise ValueError('The saved frames of this room are missing. Add its original video as well.')
        for folder in folders:
            shutil.copytree(folder, images / folder.name)
    else:
        kind = input_kind(base)
        folders = [images / capture_folder(1, kind)]
        prepare_images(base, kind, folders[0])
    first = int(folders[-1].name.split('-')[0]) + 1
    for index, clip in enumerate(clips, start=first):
        if Path(clip).suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError('Add clips as video files.')
        output = images / capture_folder(index, 'video')
        output.mkdir()
        _extract_video_frames(clip, output, CLIP_FRAME_LIMIT)
        if not any(output.glob('*.jpg')):
            raise ValueError(f'Could not extract frames from clip {index - first + 1}.')
    return sum(1 for _ in images.rglob('*.jpg'))


def save_frames(dataset: Path, kind: str, destination: Path) -> None:
    """Keep a build's prepared frames, one folder per capture, so clips can be added later."""
    images = dataset / 'images'
    if kind == 'captures':
        images.rename(destination)
    else:
        destination.mkdir()
        images.rename(destination / capture_folder(1, kind))


def reconstruct(paths: list[Path], dataset: Path, output: Path, steps: int,
                report: ProgressCallback, on_quality: Callable[[dict], None] | None = None) -> tuple[dict, int, int]:
    kind = input_kind(paths)
    dataset.mkdir()
    images = dataset / 'images'
    report('preparing', 'Extracting video frames…' if kind == 'video' else 'Preparing photos…')
    with timed('frames'):
        count = prepare_images(paths, kind, images)
    return _align_and_train(dataset, kind, count, output, steps, report, on_quality)


def reconstruct_with_clips(base: Path | list[Path], clips: list[Path], dataset: Path, output: Path, steps: int,
                           report: ProgressCallback,
                           on_quality: Callable[[dict], None] | None = None) -> tuple[dict, int, int]:
    """Rebuild a room from its earlier frames (or original upload) plus added video clips."""
    dataset.mkdir()
    report('preparing', 'Extracting frames from the added clips…')
    with timed('frames'):
        count = prepare_captures(base, clips, dataset / 'images')
    return _align_and_train(dataset, 'captures', count, output, steps, report, on_quality)


def _align_and_train(dataset: Path, kind: str, count: int, output: Path, steps: int,
                     report: ProgressCallback, on_quality: Callable[[dict], None] | None) -> tuple[dict, int, int]:
    brush = brush_binary()
    images = dataset / 'images'
    model = align_images(dataset, images, kind, count, report)
    report('preparing', 'Correcting lens distortion in the aligned images…')
    with timed('undistort'):
        training_input, model = prepare_training_data(model, images, dataset)
    registered = model.num_reg_images()
    if registered < max(MIN_VIEWS, math.ceil(count * 0.5)):
        raise ValueError(f'Only {registered} of {count} views had usable camera calibration. '
                         'Try capturing more overlapping views with the same lens and zoom.')
    camera = orient_model(model)
    quality = assess(model, count)
    LOG.info('capture check: %s', summary(quality))
    if on_quality:
        on_quality(quality)
    model.write(training_input / 'sparse')
    output.mkdir()
    write_capture(output, quality)
    with timed('training'):
        train_splat(brush, training_input, output, steps, registered, count, report)
    return camera, registered, count
