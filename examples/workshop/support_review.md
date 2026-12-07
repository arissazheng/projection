# Preserve-and-review for uncertain support links

This is an **offline move preview**, not a browser feature or projector/user study. It computes the same proposed carries as the frozen gap-veto graph. For the selected move, it flags carried links that lack affirmative contact evidence. A rejected review link leaves that object and its supported descendants behind for the current move only. Accepting a link or leaving it unanswered preserves the automatic move. The preview neither adds previously missing support links nor changes the thresholds or graph. The browser drag handler currently translates only the selected object, so the automatic support-veto comparator below is an offline research baseline, not the shipped browser behavior.

| Label set | Same moves per policy | Missed labeled carries | Wrong labeled carries | Moves with a review prompt | Review links shown |
| --- | ---: | ---: | ---: | ---: | ---: |
| TUM desk development crops | 8 | 2 | 0 | 1 | 1 |
| GraspNet 0017/0114 partial visual labels | 4 | 2 | 0 | 2 | 14 |

The table reports the proposed review policy before any answer. Both the local-contact and automatic gap-veto comparators made exactly the same labeled decisions. Review links can include objects outside the labeled subset, so those prompt counts are interface workload, not verified mistakes. None of the labeled negatives passed the direct local candidate gate. No actual reviewer supplied choices, and neither public label set was verified by interventions. This test establishes that the preview exposes uncertainty and quantifies its potential review burden; it does not establish an interaction gain.

## Reproduce

From the repository root, with the existing NumPy, SciPy, and Pillow dependencies and the public data listed in [the TUM guide](../tabletop_carry_benchmark.md) and [GraspNet guide](graspnet_replay.md):

```sh
python -m unittest discover -s tests -p 'test_support_review.py' -v
PYTHONPATH=. python examples/workshop/support_review_replay.py \
  --tum /path/to/rgbd_dataset_freiburg1_desk \
  --graspnet /path/to/graspnet/scenes --out /tmp/support_review_replay.csv
```

## Physical test that can establish benefit

1. Set up a tray or thin rigid board carrying one object. Place another object nearby, supported independently, with a small measured clearance. Record the contact and clearance independently. Use an arrangement where the second object is visually close enough to plausibly be proposed as a carry. Avoid rearranging anything during the depth recording.
2. Record one reference and at least two separated, aligned metric RGB-D views. Keep camera intrinsics, camera-to-world poses, gravity, and pixel-aligned instance masks with the capture. Check registration against an independent tabletop or measured target, especially around both interfaces. RGB video alone is sufficient for a visible lift label, but not for scoring the frozen metric depth policy.
3. Record a separate slow lift or translation of the support and retain visibility of both objects. Label which moves with the support and which stays put before examining method scores. Apply the unchanged local contact baseline to the pre-lift views. A non-carry that it does not propose is an easy negative and does not exercise the proposed safeguard.
4. Use the same edit instructions, graph inputs and scenes for automatic and review conditions. Record actual review choices separately from automatic defaults. Report wrong and missed carries on all verified labels, unresolved prompts and review time. One positive and one gate-passing negative establish an end-to-end diagnostic; a claim about the interaction needs multiple independent setups and observations of actual use.
