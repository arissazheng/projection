# Handoff: object completion (branch object-completion)

Problem: moving the kettle in Andy's kitchen left part of it behind. Causes found, in order:
1. Faint kettle splats (glass back/sides) were labelled background. Fix: `complete_objects.py` (469 splats moved; capped to kettle-sized splats, because grabbing bigger ones tears the wall).
2. The metal base plate stayed on the counter. Fix: `complete_base.py` (1,039 splats; needs min-alpha 0.01, most are very faint).
3. Big haze splats between the camera and the kettle still drew over the old spot. Fix: `clear_spot.py` (172 deleted; only valid for the start camera).

Do not: re-run `fill_holes` on the enlarged objects (it deleted ~21,500 splats nearby); trust off-axis test renders (my first side views were inside walls and flipped). Judge with `tools/viewer_view.py`, which uses the viewer's start camera.

Open:
- `fill_holes.py` constants (RING 1.2, MARGIN 0.35, CELL 0.12) are scene units, 5x the kettle. Sizing them to the object removed the smear but painted discs over the cup; the support-plane fit is also off for the pot and kettle. Belongs on `hole-inpaint`.
- Other four objects, tested with the same three steps on a clean copy (start camera, object moved right): pot unchanged (dark ghost stays on the stove); utensil holder and oil bottle no clearly better, holder has a grey halo; paper towel is WORSE (counter debris, bits of the cup and holder come along with it, because the thresholds are kettle-tuned and the towel sits among other objects). Do not run these steps on those four as they are. Other camera angles: untested.
- The kitchen's original capture is not here, so a visual-hull label (best fix for hidden backs) is not possible yet.
- `contact-shadows` was rejected; do not push it. Data lives in `examples/andys_kitchen_completed` (not committed, 227 MB).
