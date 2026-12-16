# Room Explorer

Room Explorer is a CS 180 project for making 3D walkthroughs from video or overlapping photos. The browser app opens saved rooms with camera navigation and movable objects.

## GitHub Pages

Choose **GitHub Actions** under **Settings → Pages → Build and deployment → Source**. The **Deploy Room Explorer to GitHub Pages** workflow runs on pushes to `main` and can also run from the **Actions** tab.

The project report embeds the recorded demo and links directly to the interactive player for all seven shared rooms. The hosted viewer supports gestures, keyboard and mouse, and movable objects where available. Use the local server to upload captures, rebuild rooms, and record sessions. [Open the project site](https://arissazheng.github.io/projection/)

## Run locally

On Apple Silicon macOS, install `uv`. From the repository root, run setup once and start the server. If you have the previous version running, stop it before running setup so it can move your saved rooms.

```bash
bash setup.sh
.room-explorer/venv/bin/python -m room_explorer.server
```

Select a room and choose **Enter room**. Inside the room, switch between **Gestures** and **Keyboard & mouse** at any time from the bar at the top; the room stays loaded and the app remembers your choice for next time. Press `Ctrl+C` in the server terminal to stop it. [Open Room Explorer](http://127.0.0.1:8181/)

### Navigation

- In **Gestures**, face the camera and allow camera access. Move an open palm to look around. Hold up just your index finger to move forward and lower it to stop.
- Expand **Gesture controls** under the camera preview to adjust **Palm-look sensitivity**. The original response is 100%.
- In **Keyboard & mouse**, drag in the room to look around. Walk with `W` `A` `S` `D`. Forward movement stays level as you look up or down.
- Press `R` to return to the starting view. Select **Fullscreen** to hide the browser chrome or **Rooms** to return to the room picker.
- Click **Record** to capture a session for debugging or a user study. The browser asks which screen or tab to share; choose this tab. Room Explorer records that screen, the webcam, and a log of room and mode changes plus every hand-tracking frame (pose, gesture status, landmarks). Click **Stop recording** and the files are saved in `.room-explorer/recordings/<date-time>/`. Summarize sessions with `python -m room_explorer.recording_summary .room-explorer/recordings/*`.

### Capture a room

1. Record as you move slowly through the room, keeping nearby views overlapping. Capture the positions and directions you want to explore.
2. Choose **Upload capture**, select one video or 12–500 overlapping photos, and click **Build walkthrough**.
3. Leave the server running during reconstruction. When the build finishes, select the new room from the list.

To sharpen parts of a room you already built, film short clips of those areas, click **Upload capture**, and under **Build** pick **Add clips to** followed by the room. Start each clip on a view the original capture also saw, then move in slowly and sideways. The room is rebuilt from its earlier frames plus the clips (up to 60 frames per clip) as a new room, and the original is kept. Builds keep their frames in `<scene>/frames/`, one folder per capture; rooms built before this need their original video added too.

Finished rooms are saved in `.room-explorer/scenes/`. Start the server with `--steps 2000` for a quicker build or `--steps 10000` for a longer training run. Sparse coverage can smear as you explore, and the camera can pass through surfaces.

## Segmentation and object movement

### Open the saved rooms

After cloning or pulling the repo, use Git LFS to download the shared room assets.

```bash
git lfs pull --include="examples/**"
```

| Shared room | Movable objects |
| --- | ---: |
| Andy's Kitchen | 5 |
| Arissa's Kitchen | 37 |
| Andy's Kitchen + Living Room | — |
| Hallway | 1 |
| Andy's Kitchen · Original | — |
| Arissa's Kitchen · Original | — |
| Jimmy Segmentation Test | 19 |

Andy's Kitchen + Living Room is a single reconstruction from both captures. Rooms you build or import locally also appear in the picker.

Every movable object has a dot on it; hover a dot to see the object's name.

- In **Keyboard & mouse**, press on a dot and drag to slide that object along the floor. Let go to drop it. Dragging anywhere else still looks around, so you never have to pick an object from a list or lock the view.
- In **Gestures**, the dots show what can be picked up. Center the ring on a nearby object and make a fist. Move your hand to carry the object, then open your palm to place it at its starting height. Losing hand tracking cancels the pickup.

Reopening the room restores the original object positions.

Each room opens from its saved splats and camera settings.

To share a room with the team, copy its folder (`scene.ply`, `settings.json`, `objects/`) into `examples/<name>/`, add a line for it to `BUNDLED_ROOMS` in `room_explorer/bundled_rooms.py`, and commit. `.gitattributes` keeps `scene*.ply` in Git LFS; add a pattern for the new room's `objects/*.ply` as well.

### Train and segment a new capture

On a machine with NVIDIA CUDA and CUDA-enabled PyTorch, run these commands from the repository root. Set `HF_TOKEN` in the environment before running segmentation.

```bash
bash setup.sh --cuda
python3 -m room_explorer.train path/to/room.mov --output .room-explorer/exports/my-room
python3 -m room_explorer.segment .room-explorer/exports/my-room --prompts "mug, laptop, chair"
```

Training writes `scene.ply`, `settings.json`, capture coverage in `capture.json`, and aligned views in `work/`. Segmentation adds an `objects/` folder containing the movable objects and background. Give the training command several videos to align the captures into one room. You can also pass `--frames path/to/room/frames` to start from saved capture frames. Colab provides a [single-capture notebook](notebooks/room_explorer.ipynb) and a [multi-capture notebook](notebooks/room_explorer_multi_video.ipynb) for training and downloading room exports.

To open a room trained on Colab, unzip the download into a folder that contains `scene.ply`, `settings.json` and (if segmented) `objects/`, then register it and refresh the app.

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

Pass a single object's PLY to patch one object. Each patch uses the surrounding surface colour as seen from above. The server loads the filled background when available. The interactive kitchen includes its filled background in Git LFS.

## Repository layout

| Path | Contents |
| --- | --- |
| `web/` | Browser interface, gesture controls, and object movement |
| `room_explorer/` | Server, reconstruction, CUDA training, segmentation, and scene utilities |
| `notebooks/` | Optional Colab launcher for the Python commands |
| `examples/` | Saved scenes, starting cameras, and segmented object assets |
| [`sites/`](sites/README.md) | Report, embedded viewer, and Pages build |
| [`research/`](research/README.md) | Evaluation references and archived controls |
| `setup.sh` | Installs the app locally or into a CUDA environment |
| `requirements.txt` | Python dependencies shared by local setup and Colab |

The interactive kitchen's `objects/` folder holds `objects.json`, the background splats, and one PLY per movable object. The ignored `.room-explorer/` folder holds local scenes, downloaded tools, and the Mac Python environment.

## Architecture and evaluation

Local reconstruction samples sharp frames with FFmpeg, estimates camera poses and corrects lens distortion with COLMAP, and trains a Gaussian splat with Brush. The server queues builds one at a time and serves the result to SuperSplat. COLMAP tries global mapping first and falls back to incremental mapping if fewer than 70% of views align. Set `WALKTHROUGH_MAPPER=incremental` to go straight to incremental mapping. The terminal logs timing for each stage.

The Colab notebook uses CUDA training and SAM 3 to assign splats to objects across views. It exports an object-free background and separate object assets.

For evaluation, record the number of aligned images and build times, then inspect motion between captured views. For novel-view comparisons, capture reference photos from measured floor marks and render from the same positions. Use PSNR, SSIM, or LPIPS to measure image similarity.
