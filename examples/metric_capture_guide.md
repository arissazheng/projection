# Capture guide: metric support and carry tests

This guide collects inputs for the exploratory thin-support experiment. It does not establish that phone reconstruction, support inference, or the gap verifier is accurate enough for a benchmark.

## Before recording

- Choose a static tabletop arrangement with a visible support, an object resting on it, and a neighboring object that should remain behind. Include more challenging false-support candidates separately; do not assume any of them will pass an algorithm's candidate gate.
- Put a flat, textured ruler or rigid marker near the objects, without blocking the contact area. Measure the length between clearly distinguishable endpoints in millimeters. Ensure the same endpoints can be identified from several views. A ruler is useful as an independent physical reference, not an automatically detected calibration target.
- Record at least one additional measured reference, preferably near the contact region, that will **not** be used to fit the scale. Photograph ruler markings and write down the measured lengths, units, and approximate measurement uncertainty. Check that the references remain fixed.
- When possible, measure and photograph the actual gaps or contact surfaces with a separate gauge or known spacers. A reference length establishes a scale; it does not validate local depth or guarantee that a hidden contact is visible.

## Film one scene state

1. Keep the scene and reference still. With one phone camera and fixed resolution and zoom, move slowly along overlapping views around the objects. Include oblique and low side views of the contact and nearby gaps. Do not cover the contact or enter the scene with your hand during this static portion.
2. After the static views, keep the relevant objects visible and lift the support. Record which objects follow and which remain on the table. The physical lift establishes an observed carry outcome, not a calibrated depth map.
3. Treat each object rearrangement as a new scene state. Film and label it separately. To study an overlapping hard negative, arrange and physically verify a candidate that visually appears associated with a support while a separate support actually holds it. Do not assume that a candidate passes the baseline's gate before it has been tested.
4. Keep videos and frames private unless sharing has been authorized, and inspect the video for location metadata before publishing.

## What the measurements enable

A known physical length can set the global scale of a monocular reconstruction only if its endpoints are correctly identified and reconstructed in the *same* scene coordinate system. Apply the similarity transform consistently to points and camera translations. Estimate gravity separately, for example from a verified horizontal tabletop plane. The viewer's normalized coordinates are not automatically metric or gravity calibrated. See the [COLMAP alignment documentation](https://colmap.github.io/faq.html).

A scale reference shown only in a different recording does not automatically scale an existing reconstruction. Transfer requires independently verified registration using stable shared landmarks, with held-out measurements for checking the fit. A change in object positions also invalidates treating the two captures as observations of the same contact state.

Before any metric score, check independent, held-out physical lengths and local depths or gaps near the contacts. Record error distributions, missing pixels, and visible occlusions; define acceptable error before scoring, relative to the method's decision thresholds. Stereo disparity agreement with COLMAP tracks is an internal consistency check, not an independent physical measurement. For the disparity-to-depth relationship and its limitations see the [OpenCV stereo documentation](https://docs.opencv.org/3.4/dd/d53/tutorial_py_depthmap.html).

## Replay readiness

The current gap verifier requires one reference and at least two separated, registered witness views of the **same static arrangement**, with camera intrinsics and transforms, object masks, and aligned depth in consistent metric units. Unobserved or occluded regions must remain unknown. The current scene-specific adapters do not automatically ingest ordinary phone video.

Freeze labels and method settings before scoring. Compare candidate generation, local depth/contact-plane selection, and the multi-view gap veto on identical inputs and moves; include a fused-depth or occupancy baseline where available. Report false and missed support edges and unintended and missed carries, as well as coverage and the number of false-support candidates that survive the shared candidate gate. Use new physical setups for confirmation, not additional frames of a development scene. If metric scale or independent contact-depth checks fail, do not apply the frozen meter-based thresholds as though the scene were validated.
