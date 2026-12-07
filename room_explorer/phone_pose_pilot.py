"""Reconstruct sparse camera poses from a static phone video on CPU.

Requires pycolmap, imageio-ffmpeg, imageio, Pillow, numpy and tqdm. Outputs
contain private frames and must be kept outside the repository. Monocular
reconstruction has arbitrary scale and does not provide metric depth maps.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image
import pycolmap
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New directory outside the repository')
    parser.add_argument('--count', type=int, default=85)
    parser.add_argument('--start', type=float, default=0.0)
    parser.add_argument('--end', type=float)
    parser.add_argument('--max-size', type=int, default=960)
    parser.add_argument('--max-features', type=int, default=4096)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.count < 3 or args.threads < 1 or args.max_size < 1 or args.max_features < 1:
        parser.error('frame count must be at least 3; sizes, features, and threads must be positive')
    reader = imageio.get_reader(args.video, 'ffmpeg')
    meta = reader.get_meta_data()
    fps, duration = float(meta['fps']), float(meta['duration'])
    end = min(args.end if args.end is not None else duration - 1 / fps, duration - 1 / fps)
    if not 0 <= args.start < end:
        parser.error('the requested time interval is outside the video')
    args.output.mkdir(parents=True, exist_ok=False)
    images, sparse = args.output / 'images', args.output / 'sparse'
    images.mkdir()
    sparse.mkdir()
    start = time.perf_counter()
    for index, seconds in enumerate(tqdm(np.linspace(args.start, end, args.count), desc='Extracting frames')):
        frame_number = round(seconds * fps)
        image = Image.fromarray(reader.get_data(frame_number))
        image.thumbnail((args.max_size, args.max_size), Image.Resampling.LANCZOS)
        image.save(images / f'frame_{index:03d}_{frame_number:06d}.jpg', quality=95)
    reader.close()
    extraction_seconds = time.perf_counter() - start
    feature_options = pycolmap.FeatureExtractionOptions()
    feature_options.num_threads = args.threads
    feature_options.sift.max_num_features = args.max_features
    matching_options = pycolmap.FeatureMatchingOptions()
    matching_options.num_threads = args.threads
    mapping_options = pycolmap.IncrementalPipelineOptions()
    mapping_options.num_threads = args.threads
    mapping_options.random_seed = 42
    mapping_options.min_model_size = 3
    mapping_options.multiple_models = True
    database = args.output / 'database.db'
    print('Extracting CPU SIFT', flush=True)
    pycolmap.extract_features(database, images, camera_mode=pycolmap.CameraMode.SINGLE,
                             extraction_options=feature_options, device=pycolmap.Device.cpu)
    print('Matching all pairs on CPU', flush=True)
    pycolmap.match_exhaustive(database, matching_options=matching_options, device=pycolmap.Device.cpu)
    print('Incremental mapping', flush=True)
    models = pycolmap.incremental_mapping(database, images, sparse, options=mapping_options)
    if not models:
        raise RuntimeError('No model registered; inspect sampled frames and COLMAP output')
    best_id, model = max(models.items(), key=lambda item: item[1].num_reg_images())
    model.update_point_3d_errors()
    model.export_PLY(args.output / 'sparse_points.ply')
    metrics = {
        'duration_seconds': duration, 'start_seconds': args.start, 'end_seconds': end,
        'input_frames': args.count, 'frame_long_edge_pixels': args.max_size,
        'registered_frames': model.num_reg_images(), 'models_count': len(models),
        'selected_model_id': best_id, 'sparse_points': model.num_points3D(),
        'mean_reprojection_error_px': float(model.compute_mean_reprojection_error()),
        'frame_extraction_seconds': extraction_seconds, 'total_seconds': time.perf_counter() - start,
        'cpu_threads': args.threads, 'pycolmap_version': pycolmap.__version__,
        'model_scale': 'arbitrary monocular scale', 'device': 'CPU',
    }
    (args.output / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
