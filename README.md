# Room Window

Room Window is a CS 180 project for exploring a captured room in a browser. The multi-view walkthrough builds a 3D scene from a video or photo set. The single-photo viewer uses estimated depth to create parallax for a display or projection.

## Multi-view walkthrough

On Apple Silicon macOS, install `uv` and Node.js with `npm`. Run setup and start the server from the repository root.

```bash
bash scripts/setup_walkthrough.sh
.walkthrough-venv/bin/python -m pipeline.walkthrough
```

Open [Room Walkthrough](http://127.0.0.1:8181/). Click **Import capture**, choose one video or 12–500 overlapping photos of the same room, and click **Build walkthrough**. Leave the server running while it aligns the views and trains the scene. Select a saved scene at the top of the same page to explore it.

Drag to look around, use `W` `A` `S` `D` to move, and press `R` to reset. Movement stays level as you look up or down. **Fullscreen** fills the display with the viewer and keeps the camera inset visible when gestures are enabled.

Click **Enable gestures** and allow browser camera access. Move an open palm side to side or up and down to look around. To reposition your hand, close it or lower it. Hold up just your index finger to move forward and lower it to stop. Mouse and keyboard controls are available when your hand is idle. The camera feed and hand tracking run in the tab.

Move slowly through the room while recording. Keep nearby views overlapping and film toward the angles you want to explore. Sparsely captured angles can smear, and the camera can pass through surfaces.

Processing runs locally. The app saves finished scenes in `.walkthrough-data/` so they reopen without training. Use `--steps 10000` when starting the server to train new imports longer, or `--steps 2000` for a quick preview of a new capture.

For video, the importer decodes three candidate frames for each one it keeps and keeps the sharpest. Camera alignment tries COLMAP's global mapper (GLOMAP) first and falls back to incremental mapping if global places fewer than 70% of the frames. Set `WALKTHROUGH_MAPPER=incremental` before starting the server to skip the global mapper. The server log prints a `timing` line for each stage.

### Move segmented objects

With Git LFS installed, download the background for the sample room from the repository root.

```bash
git lfs pull --include="data/room1_scene/scene_without_objects.ply"
```

Select **Room 1 · Movable objects** from the scene menu. Choose an object from the **Object to move** menu and drag in the viewer to slide it horizontally. The ring marks the selected object. Choose **Explore room** to return to camera controls. Reopening the scene resets object positions.

To segment a new capture, run the SAM 3 step in the [Colab notebook](colab/Room_Window_Colab.ipynb) after reconstruction. Open the walkthrough in the notebook to use the generated objects.

Moving an object can expose a gap in the capture: floor or tabletop it covered in every frame. The offline hole-fill tool patches the flat surface under every segmented object (about 30 s for Room 1) and writes a background the walkthrough serves automatically when it exists.

```bash
.walkthrough-venv/bin/python -m pipeline.hole_fill \
  data/room1_scene/scene_without_objects.ply data/room1_objects/objects.json \
  data/room1_scene/scene_without_objects_filled.ply
```

Pass a single object's PLY instead of `objects.json` to patch one object. The patch takes the surrounding surface's colour as seen from above; it has no texture yet, and walls behind objects are not patched. Filled backgrounds are generated files and stay out of Git.

## Single-photo projection

Run setup and prepare a scene from the repository root. Substitute your own image path.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pipeline.prepare_scene path/to/room.jpg --name room
python3 -m http.server 8180 -d viewer
```

Open [Room Window](http://localhost:8180/) and select the scene. The first preparation run downloads the depth model. Use `--model small|base|large`, `--near`, `--far`, and `--edge-threshold` to tune the result. The generated folder in `viewer/scenes/` contains disparity and layer diagnostics.

| Control | Action |
| --- | --- |
| Mouse / scroll | Move the virtual eye / adjust distance |
| `M` | Cycle through Mouse, Head, and Gestures |
| `0` | Reset the mouse and gesture viewpoint |
| `1` `2` `3` | Show both layers, foreground only, or background only |
| `C` | Start or finish projector calibration |
| `H` / `F` | Toggle the controls / toggle fullscreen |

### Head tracking and gestures

Use **Head** to track the viewer through the browser camera. For hand gestures, run `.venv/bin/python -m gestures.server` in a second terminal and choose **Gestures**. Hold your palm about 40–80 cm from the camera and face it toward the lens. Add `--demo` to cycle through gestures without a camera.

| Gesture | Action |
| --- | --- |
| Open palm | Move your hand to steer the view |
| Index finger | Move forward |
| Index and middle fingers | Move back |
| Index, middle, and ring fingers | Reset the view |
| Fist or no hand | Hold the view |

### Projector calibration

1. Measure the displayed image and set **Screen width** in meters. Set **Reference eye distance** to the usual viewing distance. To match the photo's horizontal field of view, use `screenWidth / (2 * tan(photoHFOV / 2))`.
2. In **Head** mode, set **Webcam FOV**, **Webcam above screen top**, and **Webcam z offset**. Check the eye position in the HUD from a measured spot.
3. Tune **Near distance** and **Far distance** to match the room's proportions. The depth estimate has relative scale, so a measured wall distance helps.
4. Press `C` and drag the corners onto the physical display rectangle. Use `Tab` to change corners, arrow keys to nudge, and `R` to reset the corners.

## Repository layout

| Path | Contents |
| --- | --- |
| `pipeline/` | Capture reconstruction, scene preparation, and the local walkthrough server |
| `viewer/walkthrough/` | Walkthrough importer and scene library |
| `viewer/index.html`, `viewer/style.css`, `viewer/js/` | Single-photo viewer, tracking, and calibration |
| `gestures/` | Hand classification, camera preview, and WebSocket server |
| `scripts/setup_walkthrough.sh` | Walkthrough dependency setup |

See the [project plan](PLAN.md) for architecture and evaluation.
