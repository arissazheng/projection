# Thin-support carry pilot

This offline experiment tests which annotated objects would move together in a room editor. It does not change the browser viewer or gesture behavior. A mouse pad and an envelope are useful stress cases because their surface is near the desktop underneath.

## Reproduce

From the repository root, use Python with NumPy, SciPy, Pillow, and tqdm installed. Download the [TUM RGB-D Freiburg 1 desk archive](https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz) and unpack it outside the repository. The archive and captured images are not included in this branch. Run:

```sh
python -m room_explorer.thin_support_pilot \
  /path/to/rgbd_dataset_freiburg1_desk \
  examples/tum_carry_annotations.json \
  /tmp/tum_thin_support_pilot.csv --no-capture
```

Compare the output with `examples/tum_thin_support_pilot.csv`. The run also emits an `_edges.json` beside the output, with candidate gaps, footprint overlaps, and eligibility flags. `--no-capture` removes the optional Qualia dependency. This entry point needs neither CUDA nor scene reconstruction. To reproduce the simpler snap-only / inferred / labelled reference experiment, substitute `room_explorer.carry_replay` for `room_explorer.thin_support_pilot` and use a different output path.

## Comparison

All variants use the same manually marked object polygons and four scripted parent moves across two previously inspected crops of a single sequence. Expected carries are transitive descendants of the moved parent in the manually labelled graph. We compare sets of moved objects, not simulated drops or motion trajectories. The labelled comparison has access to the answers by design.

| Method | Correct carries (of 8) | Missed | Unintended | Exact moves (of 4) |
|---|---:|---:|---:|---:|
| Original box heuristic | 2 | 6 | 0 | 0 |
| Levelled box heuristic | 4 | 4 | 0 | 1 |
| Local contact depth | 6 | 2 | 0 | 3 |
| Local contact depth + multi-view filtering | 6 | 2 | 0 | 3 |
| Labelled reference | 8 | 0 | 0 | 4 |

The levelled ablation uses the dataset's motion-capture coordinate frame and estimates the desk height from depth in the desk polygon. Local scoring compares a child's lower region with nearby points on candidate supports rather than using the top of their full boxes. The multi-view variant filters parent samples contradicted by at least two clean free-space observations, unless a view also sees a compatible depth. It does not propagate instance masks or reconstruct unobserved contact geometry.

Local scoring recovered both object-on-thin-support links. The envelope itself still did not attach to the desk, so a move of that desk left the envelope and controller behind. Multi-view filtering changed no carry decisions in these crops. This is an exploratory result with hand masks, motion-capture poses, and sensor depth. It does not show a gain on held-out RGB-only phone captures, a multi-view advantage, or a benefit in the projected installation.
