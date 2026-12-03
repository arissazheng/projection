# Room Window

Room Window is a CS 180 project for walking through a 3D room built from a video or a set of overlapping photos. The browser app handles capture uploads, camera navigation, and moving segmented objects.

## Run locally

On Apple Silicon macOS, install `uv`. Run setup and start the server from the repository root.

```bash
bash scripts/setup_walkthrough.sh
.walkthrough-venv/bin/python -m pipeline.walkthrough
```

Open the app and select a saved room from the scene menu. Press `Ctrl+C` in the server terminal to stop it. [Open Room Window](http://127.0.0.1:8181/)

### Navigation

- Drag to look around, use `W` `A` `S` `D` to move, and press `R` to reset. Forward movement stays level as you look up or down.
- Click **Enable gestures** and allow camera access. Move an open palm to look around. Hold up just your index finger to move forward and lower it to stop.
- Use **Fullscreen** to present the scene. The camera inset stays visible while gestures are enabled.

### Capture a room

1. Record as you move slowly through the room, keeping nearby views overlapping. Capture the positions and directions you want to explore.
2. Click **Import capture**, choose one video or 12–500 overlapping photos, and click **Build walkthrough**.
3. Leave the server running during reconstruction. When the build finishes, open the room from the scene menu.

Finished rooms are saved in `.walkthrough-data/`. Start the server with `--steps 2000` for a quicker build or `--steps 10000` for a longer training run. Sparse coverage can smear as you explore, and the camera can pass through surfaces.

## Segmentation and object movement

### Try Room 1

If the sample room is missing from the scene menu, fetch its background with Git LFS from the repository root.

```bash
git lfs pull --include="data/room1/objects/scene_without_objects.ply"
```

Select **Room 1 · Movable objects**, then pick an item from **Object to move**. The ring marks the selected item. Drag to slide it horizontally. Choose **Explore room** to return to camera controls. Reopen the scene to reset object positions.

### Segment a new capture

1. Open the notebook on a GPU runtime. Run Steps 1–5 to set up the repo and reconstruct the room. [Colab notebook](colab/room_window.ipynb)
2. Add a Colab secret named `HF_TOKEN` from an account with SAM 3 access. In Step 7, enter comma-separated object names or leave the prompt field blank to use the defaults.
3. Run Step 8 to open the room with the detected objects. Use Step 9 to download the scene and object files.

Moving an object can expose gaps or fragments. The offline hole-fill tool can patch a flat support surface. This command writes a patched background for the sample mug.

```bash
.walkthrough-venv/bin/python -m pipeline.hole_fill \
  data/room1/objects/scene_without_objects.ply \
  data/room1/objects/object_08_mug.ply /tmp/room1-patched.ply
```

## Repository layout

| Path | Contents |
| --- | --- |
| `viewer/` | The room browser, gesture controls, and object movement |
| `pipeline/` | Flask server, room reconstruction, splat file I/O, and offline hole filling |
| `colab/` | GPU training, SAM 3 segmentation, and the notebook |
| `data/room1/` | Sample room settings and a bundle of segmented objects |
| `scripts/` | Local setup and the browser asset installer shared with Colab |
| `requirements.txt` | Python dependencies shared by local setup and Colab |

Room 1 uses the same object bundle layout as a segmented capture. Its `objects/` folder holds `objects.json`, the background `scene_without_objects.ply`, and one PLY per movable object. Local builds and downloaded tools are stored in the ignored `.walkthrough-data/` and `.walkthrough-tools/` directories.

## Architecture and evaluation

Local reconstruction samples sharp frames with FFmpeg, estimates camera poses and corrects lens distortion with COLMAP, and trains a Gaussian splat with Brush. The server queues builds one at a time and serves the result to SuperSplat. COLMAP tries global mapping first and falls back to incremental mapping if fewer than 70% of views align. Set `WALKTHROUGH_MAPPER=incremental` to go straight to incremental mapping. The terminal logs timing for each stage.

The Colab notebook uses CUDA training and SAM 3 to assign splats to objects across views. It exports an object-free background and separate object assets. Gesture-based grabbing, surface-aware placement, and rotation are future work.

For evaluation, record the number of aligned images and build times, then inspect motion between captured views. For novel-view comparisons, capture reference photos from measured floor marks and render from the same positions. Use PSNR, SSIM, or LPIPS to measure image similarity.
