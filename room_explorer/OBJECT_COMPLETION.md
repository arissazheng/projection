# Object completion

When an object is moved, parts of it can stay behind. Run these on a copy of a scene with `objects/`:

1. `python -m room_explorer.complete_objects DIR/objects --objects 1` moves faint, kettle-sized background splats near the object into it.
2. `python -m room_explorer.complete_base DIR/objects --objects 1 --radius 1.3 --min-height 0 --max-sat 0.25 --min-alpha 0.01` moves its base (plate, rim) off the counter.
3. `python -m room_explorer.clear_spot DIR --object 1` deletes big haze splats that still paint the old spot from the start camera (DIR holds `settings.json`).

Check with `python tools/viewer_view.py BEFORE_DIR AFTER_DIR out.png --object 1 --zoom 1.1`.
Only the kettle in Andy's kitchen improves. On the pot, holder, oil bottle it did not help, and on the paper towel it made things worse (see HANDOFF.md). Steps 1 and 2 use scene-unit thresholds; step 3 is tied to the start camera.
