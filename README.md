# Room Explorer

Room Explorer is a CS 180 project for walking through a 3D room built from a video or a set of overlapping photos. The browser app handles capture uploads, camera navigation, and moving segmented objects.

## Run locally

On Apple Silicon macOS, install `uv`. From the repository root, run setup once and start the server. If you have the previous version running, stop it before running setup so it can move your saved rooms.

```bash
bash setup.sh
.room-explorer/venv/bin/python -m room_explorer.server
```

Open the app and select a saved room from the scene menu. Press `Ctrl+C` in the server terminal to stop it. [Open Room Explorer](http://127.0.0.1:8181/)

To stay on the latest version of your branch without pulling by hand, start the server with `bash follow-branch.sh` instead. It pulls every 20 seconds and restarts the server when server code changes. After an update, reload the page to use the new version.

### Navigation

- Drag to look around, use `W` `A` `S` `D` to move, and press `R` to reset. Forward movement stays level as you look up or down.
- Click **Enable gestures** and allow camera access. The gestures:
  - **Aim** (open hand or index finger): a small circle follows your index fingertip. Every movable object shows a labeled dot; when the circle is over one it glows and says "pinch".
  - **Pinch** (thumb to index) while an object is outlined: picks it up. Move your hand to drag it, then open your fingers to set it down.
  - **Two fingers** (index and middle, a V): walks forward. Change pose to stop.
  - **Fist**: looks around. Move the fist to turn.
- Only rooms with segmented objects have something to pick up. The best example is **Andy's Kitchen · Interactive**, with five hand-labeled objects (lidded pot, kettle, utensil holder, paper towel roll, oil bottle). **Jimmy segmentation test** has 19 automatic segments, several of them mislabeled or scattered. Both need `git lfs pull` (below). In other rooms the pointer still shows and the status says "No movable objects in this room". If a room is missing from the scene menu, run the `git lfs pull` command below and restart the server.
- Click **Record** to capture a session for debugging or a user study. The browser asks which screen or tab to share; choose this tab. Room Explorer records that screen, the webcam, and a log of every hand-tracking frame (pose, pinch strength, pointer position, highlighted object, picks and drops). Click **Stop recording** and the files are saved in `.room-explorer/recordings/<date-time>/`. Summarize sessions with `python -m room_explorer.recording_summary .room-explorer/recordings/*`.
- Use **Fullscreen** to present the scene. The camera inset stays visible while gestures are enabled.

### Capture a room

1. Record as you move slowly through the room, keeping nearby views overlapping. Capture the positions and directions you want to explore.
2. Click **Import capture**, choose one video or 12–500 overlapping photos, and click **Build walkthrough**.
3. Leave the server running during reconstruction. When the build finishes, open the room from the scene menu.

Moved objects can leave a partial copy behind (splats segmentation missed) and look see-through (rooms fit objects with faint splats). `python -m room_explorer.clean_objects <room>/objects` moves the missed splats into each object, thickens object opacity, and writes `*_clean.ply` files that the server prefers; the originals are kept. Andy's Kitchen · Interactive ships cleaned.

To sharpen parts of a room you already built, film short clips of those areas, click **Import capture**, and pick **Add clips to <room>** under **Build**. Start each clip on a view the original capture also saw, then move in slowly and sideways. The room is rebuilt from its earlier frames plus the clips (up to 60 frames per clip) as a new room, and the original is kept. Builds keep their frames in `<scene>/frames/`, one folder per capture; rooms built before this need their original video added too.

Finished rooms are saved in `.room-explorer/scenes/`. Start the server with `--steps 2000` for a quicker build or `--steps 10000` for a longer training run. Sparse coverage can smear as you explore, and the camera can pass through surfaces.

## Segmentation and object movement

### Open the shared rooms

After cloning or pulling the repo, use Git LFS to download the two saved reconstructions.

```bash
git lfs pull --include="examples/andys_kitchen/scene.ply,examples/andys_kitchen_interactive/**,examples/jimmy_segmentation_test/objects/scene_without_objects.ply"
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

## Final project write-up

| Path | Contents |
| --- | --- |
| `paper/` | The 4-page paper "When More Views Hurt" (`free-space-voting.typ`, built PDF and figures) |
| `docs/` | Project web page with the story, figures, timeline and paper PDF |
| `research/` | Prior-work search and positioning report, research notes, and the course scope check |
| `examples/workshop/` | Experiments behind every number in the paper |

Preview the web page locally from the repository root, then open http://localhost:8000/:

```bash
python3 -m http.server 8000 -d docs
```

Rebuild the paper:

```bash
python paper/make_figures.py && python -c "import typst; typst.compile('paper/free-space-voting.typ', output='paper/free-space-voting.pdf')"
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
