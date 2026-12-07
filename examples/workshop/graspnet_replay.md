# Measured-depth carry replay on two GraspNet scenes

This diagnostic asks whether a local geometry selector produces candidate supports that can be tested by a conservative multiview gap veto. It is separate from the TUM development replay and uses the same frozen selectors. Public GraspNet scenes 0017 (Kinect) and 0114 (RealSense) provide metric RGB-D, object masks, camera intrinsics and table-frame poses. The input labels in `rgbd_graspnet_visual_pairs.json` are static visual judgments, not observed lifts. Unresolved relations are explicitly marked unknown and excluded from the score.

Each scene used an annotated tabletop patch to check depth alignment. Two of three nominated witness views per scene met the alignment criteria; results use those witnesses only. A move is exact here only on its labeled subset, not necessarily on all objects in the scene.

| Scene | Method | Exact partial moves | Missed labeled carries | Unintended labeled carries |
| --- | --- | ---: | ---: | ---: |
| 0017 | Levelled boxes, contact plane, local contact, or local + veto | 2/2 | 0 | 0 |
| 0114 | Levelled boxes | 1/2 | 1 | 0 |
| 0114 | Contact plane, local contact, or local + veto | 0/2 | 2 | 0 |

None of the three visually labeled negative pairs entered the local candidate gate. Among 21 assessed candidate interfaces, the gap test returned 4 contact and 17 unknown decisions, with no gap decisions. The local and gap-veto edit sets were therefore identical. This replay does not estimate the ability to reject a plausible wrong carry. In scene 0114 the apparent knife-in-mug case was rejected by observed height ordering before the veto; its static visual label was not lift-verified.

## Reproduce

Obtain scenes `0017` and `0114` under `scenes/` using the [GraspNet dataset instructions](https://graspnet.net/datasets.html). Keep datasets outside the repository and follow the source terms. Extract the RGB/depth/mask files, metadata, and camera transforms for the sensors and frames listed in the JSON annotation. The replay requires NumPy, SciPy, and Pillow. From the repository root:

```sh
PYTHONPATH=. python examples/workshop/rgbd_graspnet_replay.py \
  /path/to/graspnet/scenes examples/workshop/rgbd_graspnet_visual_pairs.json \
  /tmp/graspnet_replay.json
```

The command prints alignment and partial scores and writes full candidate and decision records to the requested JSON. A diagnostic follow-up should use a positive carry verified by a lift and a nearby non-carry that the unchanged baseline actually predicts.
