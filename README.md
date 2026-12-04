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

## Segmentation and object movement

### Open the shared rooms

After cloning or pulling the repo, use Git LFS to download the two saved reconstructions.

```bash
git lfs pull --include="examples/andys_kitchen/**,examples/andys_kitchen_interactive/**"
```

- **Andy's Kitchen** opens the reconstruction saved from `IMG_3049`, with its original starting camera.
- **Andy's Kitchen · Interactive** includes a lidded pot, electric kettle, utensil holder, paper towel roll, and oil bottle. With gestures enabled, center the ring on a nearby object and make a fist. Move your hand to carry the object, then open your palm to place it at its starting height. Losing hand tracking cancels the pickup.

For mouse control, pick an item from **Object to move** and drag it horizontally. Choose **Explore room** to resume navigation. Reopening the scene resets object positions.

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

Moving an object can expose a surface that was hidden throughout the capture. Pass `--patch-surfaces` to the segmentation command to estimate flat surfaces beneath movable objects. If the aligned training data is stored separately, pass its directory with `--work`. To patch an existing export, run the hole-fill tool on its object bundle.

```bash
.room-explorer/venv/bin/python -m room_explorer.fill_holes \
  .room-explorer/exports/my-room/objects/scene_without_objects.ply \
  .room-explorer/exports/my-room/objects/objects.json \
  .room-explorer/exports/my-room/objects/scene_without_objects_filled.ply
```

Segmented objects can come out with stray clusters and holes. `room_explorer.refine_objects` drops clusters separated from each object's body and moves background splats that sit inside the object's footprint, above its support surface and connected to it, into the object. Run it on an object bundle before the hole-fill tool. It keeps the first originals as `*.orig.ply`.

```bash
.room-explorer/venv/bin/python -m room_explorer.refine_objects .room-explorer/exports/my-room/objects
```

Pass a single object's PLY to patch one object. Each patch uses the surrounding surface colour as seen from above. The server loads the filled background when available. The interactive kitchen includes its filled background in Git LFS.

## Repository layout

| Path | Contents |
| --- | --- |
| `web/` | Browser interface, gesture controls, and object movement |
| `room_explorer/` | Server, reconstruction, CUDA training, segmentation, and scene utilities |
| `notebooks/` | Optional Colab launcher for the Python commands |
| `examples/` | Saved scenes, starting cameras, and segmented object assets |
| `setup.sh` | Installs the app locally or into a CUDA environment |
| `requirements.txt` | Python dependencies shared by local setup and Colab |

The interactive kitchen's `objects/` folder holds `objects.json`, the background splats, and one PLY per movable object. The ignored `.room-explorer/` folder holds local scenes, downloaded tools, and the Mac Python environment.

## Architecture and evaluation

Local reconstruction samples sharp frames with FFmpeg, estimates camera poses and corrects lens distortion with COLMAP, and trains a Gaussian splat with Brush. The server queues builds one at a time and serves the result to SuperSplat. COLMAP tries global mapping first and falls back to incremental mapping if fewer than 70% of views align. Set `WALKTHROUGH_MAPPER=incremental` to go straight to incremental mapping. The terminal logs timing for each stage.

The Colab notebook uses CUDA training and SAM 3 to assign splats to objects across views. It exports an object-free background and separate object assets.

For evaluation, record the number of aligned images and build times, then inspect motion between captured views. For novel-view comparisons, capture reference photos from measured floor marks and render from the same positions. Use PSNR, SSIM, or LPIPS to measure image similarity.
