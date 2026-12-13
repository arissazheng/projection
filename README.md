# Room Explorer

Room Explorer is a CS 180 project for walking through a 3D room built from a video or a set of overlapping photos. The browser app handles capture uploads, camera navigation, and moving segmented objects.

## Run locally

On Apple Silicon macOS, install `uv`. From the repository root, run setup once and start the server. If you have the previous version running, stop it before running setup so it can move your saved rooms.

```bash
bash setup.sh
.room-explorer/venv/bin/python -m room_explorer.server
```

Open the app, select a room on the left, then choose a view mode on the right. Press `Ctrl+C` in the server terminal to stop it. [Open Room Explorer](http://127.0.0.1:8181/)

### Navigation

- In **Keyboard & mouse**, drag in the room to look around. Walk with `W` `A` `S` `D`. Forward movement stays level as you look up or down.
- Press `R` to return to the starting view.
- In **Camera gestures**, face the camera and allow camera access. Move an open palm to look around. Hold up just your index finger to move forward and lower it to stop.
- Select **Fullscreen** to hide the browser chrome, or **Rooms** to choose another room or view mode.
- Click **Record** to capture a session for debugging or a user study. The browser asks which screen or tab to share; choose this tab. Room Explorer records that screen, the webcam, and a log of room and mode changes plus every hand-tracking frame (pose, gesture status, landmarks). Click **Stop recording** and the files are saved in `.room-explorer/recordings/<date-time>/`. Summarize sessions with `python -m room_explorer.recording_summary .room-explorer/recordings/*`.

### Projector mode

If you already installed Room Explorer, rerun `bash setup.sh` to download the pose model. Move the browser onto the projector display, select a room, and choose **Projector**.

1. Aim the camera toward the wall from behind the player. Keep both shoulders and hips in view across the walking area. The feet and projection corners can be outside the camera frame. Raise or offset the projector so its beam clears the walking area. In a dark room, aim a soft light at the player and keep it off the wall.
2. Leave **Tracking** set to **Upper body** and choose the camera in the preview. Select **Enter room**, face the wall, and stand still briefly while tracking starts.
3. Take short steps toward the wall to move deeper into the room, away to back up, and sideways to strafe. Forward and backward movement update when torso length, shoulder width, and hip width change in the same direction. Press `C` to open Projector controls, or `R` to reset the virtual view and take a new starting position.

Use the arrow keys to look around. With **Head aim** enabled, start upright, then tilt your head toward either shoulder and hold briefly to turn the view in that direction. Straighten your head to stop turning. Head aim uses both ears and shoulders. Upper-body tracking pauses if your shoulders or hips leave the frame.

If the camera can see the player's feet across the entire walking area, choose **Floor marks** for perspective calibration. Mark a rectangle roughly 1.5 m on each side, with the front edge parallel to the wall. Follow the on-screen order to capture all four corners and the center. The preview dot shows where the camera sees your feet.

In a room with movable objects, hold an open palm beside your body, center the reticle on a nearby object, then make a fist to pick it up. Move your hand to carry it and open your palm to place it. If tracking drops mid-grab, the object returns to its pickup position. Use a wireless keyboard or have someone operate setup from the computer.

### Capture a room

1. Record as you move slowly through the room, keeping nearby views overlapping. Capture the positions and directions you want to explore.
2. Choose **Upload capture**, select one video or 12–500 overlapping photos, and click **Build walkthrough**.
3. Leave the server running during reconstruction. When the build finishes, select the new room from the list.

To sharpen parts of a room you already built, film short clips of those areas, click **Upload capture**, and under **Build** pick **Add clips to** followed by the room. Start each clip on a view the original capture also saw, then move in slowly and sideways. The room is rebuilt from its earlier frames plus the clips (up to 60 frames per clip) as a new room, and the original is kept. Builds keep their frames in `<scene>/frames/`, one folder per capture; rooms built before this need their original video added too.

Finished rooms are saved in `.room-explorer/scenes/`. Start the server with `--steps 2000` for a quicker build or `--steps 10000` for a longer training run. Sparse coverage can smear as you explore, and the camera can pass through surfaces.

## Segmentation and object movement

### Open the shared rooms

After cloning or pulling the repo, use Git LFS to download the shared room assets.

```bash
git lfs pull --include="examples/**"
```

- **Andy's Kitchen** opens the reconstruction saved from `IMG_3049`, with its original starting camera.
- **Arissa's Kitchen 6** opens Arissa's kitchen reconstruction, with its original starting camera.
- **Jimmy segmentation test** opens the shared room with 19 segmented objects.
- **Andy's Kitchen · Interactive** includes a lidded pot, electric kettle, utensil holder, paper towel roll, and oil bottle. With gestures enabled, center the ring on a nearby object and make a fist. Move your hand to carry the object, then open your palm to place it at its starting height. Losing hand tracking cancels the pickup.

In **Keyboard & mouse**, choose an item from **Move object** and drag it in the room. Selecting an item locks the view. Click **Done** to walk again. Reopening the room restores the original object positions.

The rooms open directly from their saved splats and camera settings, so everyone can see the same reconstruction without processing the original video.

### Train and segment a new capture

On a machine with NVIDIA CUDA and CUDA-enabled PyTorch, run these commands from the repository root. Set `HF_TOKEN` in the environment before running segmentation.

```bash
bash setup.sh --cuda
python3 -m room_explorer.train path/to/room.mov --output .room-explorer/exports/my-room
python3 -m room_explorer.segment .room-explorer/exports/my-room --prompts "mug, laptop, chair"
```

Training writes `scene.ply`, `settings.json`, and the aligned views in `work/`. Segmentation adds an `objects/` folder containing the movable objects and background. The [Colab notebook](notebooks/room_explorer.ipynb) runs the same commands on a GPU runtime and can download the viewer files as a ZIP.

For a room built from several captures (a main video plus clips added with **Add clips to**), pass every video with the main one first, or the room's saved frames with `--frames .room-explorer/scenes/<id>/frames`. [`room_explorer_multi_video.ipynb`](notebooks/room_explorer_multi_video.ipynb) runs this on Colab from a frames ZIP or the videos in a Drive folder, saving each step to Drive.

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
