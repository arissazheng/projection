# Room Explorer

Room Explorer is a CS 180 project for walking through a 3D room built from a video or a set of overlapping photos. The browser app handles capture uploads, camera navigation, and moving segmented objects.

## Run locally

On Apple Silicon macOS, install `uv`. From the repository root, run setup once and start the server. If you have the previous version running, stop it before running setup so it can move your saved rooms.

```bash
bash setup.sh
.room-explorer/venv/bin/python -m room_explorer.server
```

Open the app and select a saved room from the scene menu. Press `Ctrl+C` in the server terminal to stop it. [Open Room Explorer](http://127.0.0.1:8181/)

### Navigation

- Drag to look around, use `W` `A` `S` `D` to move, and press `R` to reset. Forward movement stays level as you look up or down.
- Click **Enable gestures** and allow camera access. Move an open palm to look around. Hold up just your index finger to move forward and lower it to stop.
- Use **Fullscreen** to present the scene. The camera inset stays visible while gestures are enabled.

### Capture a room

1. Record as you move slowly through the room, keeping nearby views overlapping. Capture the positions and directions you want to explore.
2. Click **Import capture**, choose one video or 12–500 overlapping photos, and click **Build walkthrough**.
3. Leave the server running during reconstruction. When the build finishes, open the room from the scene menu.

Finished rooms are saved in `.room-explorer/scenes/`. Start the server with `--steps 2000` for a quicker build or `--steps 10000` for a longer training run. Sparse coverage can smear as you explore, and the camera can pass through surfaces.

### Capture check

Right after camera alignment, before training, each build grades the capture as good, fair, or poor and shows the grade in the build list. A capture filmed mostly from one spot aligns fine but breaks apart as you walk, so a poor grade is the cue to re-film while walking through the room instead of waiting for training to finish.

- **Room vs. travel** compares the median distance from the first camera to the room's surfaces with how far the camera moved. Walking through a room scores about 1–2; turning in place or shuffling a few centimetres scores 5–20. Good is 2 or less and poor is above 4.
- **Well-placed points** is the share of 3D points seen from views at least 5° apart. Below 30% the grade drops to poor.

The build saves the grade and every aligned camera position in `capture.json` beside `scene.ply`. When you open the room, a note shows the grade, and walking stays within a short distance of the filmed camera path, where the reconstruction holds together. Rooms built before the check have no `capture.json` and are not limited. CUDA training on Colab writes `capture.json` too, and `--import-scene` brings it along.

## Segmentation and object movement

### Open the shared rooms

After cloning or pulling the repo, use Git LFS to download the two saved reconstructions.

```bash
git lfs pull --include="examples/andys_kitchen/scene.ply,examples/jimmy_segmentation_test/objects/scene_without_objects.ply"
```

- **Andy's Kitchen** opens the reconstruction saved from `IMG_3049`, with its original starting camera.
- **Jimmy segmentation test** opens the saved segmented room. Pick an item from **Object to move** and drag to slide it horizontally. Choose **Explore room** to return to camera controls. Reopen the scene to reset object positions.

Both rooms open directly from their saved splats and camera settings, so everyone can see the same reconstruction without processing the original video.

### Train and segment a new capture

On a machine with NVIDIA CUDA and CUDA-enabled PyTorch, run these commands from the repository root. Set `HF_TOKEN` in the environment before running segmentation.

```bash
bash setup.sh --cuda
python3 -m room_explorer.train path/to/room.mov --output .room-explorer/exports/my-room
python3 -m room_explorer.segment .room-explorer/exports/my-room --prompts "mug, laptop, chair"
```

Training writes `scene.ply`, `settings.json`, and the aligned views in `work/`. Segmentation adds an `objects/` folder containing the movable objects and background. The [Colab notebook](notebooks/room_explorer.ipynb) runs the same commands on a GPU runtime and can download the viewer files as a ZIP.

To view the result on your Mac, extract the ZIP and register the folder containing `scene.ply` and `settings.json`. The new room appears in your scene menu when you refresh.

```bash
.room-explorer/venv/bin/python -m room_explorer.server --import-scene path/to/my-room
```

Moving an object can expose gaps or fragments. The offline hole-fill tool can patch a flat support surface. This command writes a patched background for the sample mug.

```bash
.room-explorer/venv/bin/python -m room_explorer.fill_holes \
  examples/jimmy_segmentation_test/objects/scene_without_objects.ply \
  examples/jimmy_segmentation_test/objects/object_08_mug.ply /tmp/jimmy-patched.ply
```

## Repository layout

| Path | Contents |
| --- | --- |
| `web/` | Browser interface, gesture controls, and object movement |
| `room_explorer/` | Server, reconstruction, CUDA training, segmentation, and scene utilities |
| `notebooks/` | Optional Colab launcher for the Python commands |
| `examples/` | The two shared rooms, their starting cameras, and Jimmy's segmented objects |
| `setup.sh` | Installs the app locally or into a CUDA environment |
| `requirements.txt` | Python dependencies shared by local setup and Colab |

Jimmy segmentation test uses the same object bundle layout as a segmented capture. Its `objects/` folder holds `objects.json`, the background `scene_without_objects.ply`, and one PLY per movable object. The ignored `.room-explorer/` folder holds local scenes, downloaded tools, and the Mac Python environment.

## Architecture and evaluation

Local reconstruction samples sharp frames with FFmpeg, estimates camera poses and corrects lens distortion with COLMAP, and trains a Gaussian splat with Brush. The server queues builds one at a time and serves the result to SuperSplat. COLMAP tries global mapping first and falls back to incremental mapping if fewer than 70% of views align. Set `WALKTHROUGH_MAPPER=incremental` to go straight to incremental mapping. The terminal logs timing for each stage.

The Colab notebook uses CUDA training and SAM 3 to assign splats to objects across views. It exports an object-free background and separate object assets. Gesture-based grabbing, surface-aware placement, and rotation are future work.

For evaluation, record the number of aligned images and build times, then inspect motion between captured views. For novel-view comparisons, capture reference photos from measured floor marks and render from the same positions. Use PSNR, SSIM, or LPIPS to measure image similarity.
