# Benchmarking thin supports without a projector

In a tabletop edit, a move of a tray should carry the object resting on it while leaving nearby objects on the desk. Test this behavior by predicting a support graph once and replaying scripted moves on that graph. No renderer, gesture input, projector, or physics engine is needed for this test.

## CPU smoke test

Use the [TUM RGB-D Freiburg 1 desk recording](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) and the two annotated crops already used in the thin-support pilot. These crops are development examples, not held-out scenes. From the repo root with `numpy`, `scipy` and `Pillow` installed:

```sh
python -m unittest discover -s tests -v
python -m room_explorer.thin_support_pilot \
  /path/to/rgbd_dataset_freiburg1_desk examples/tum_carry_annotations.json \
  /tmp/tum-contact-plane.csv --contact-plane --no-capture
```

To compare every move against the archived development run without writing outputs into the repository:

```sh
python -m room_explorer.reproduce_thin_support /path/to/rgbd_dataset_freiburg1_desk
```

A CPU rerun matched all archived rows on the original TUM sequence. This is a reproducibility check on development data, not a new held-out experiment. The multi-view sample-filtering variant made the same carry predictions as local depth on those crops; the separate gap-veto verifier still needs a diagnostic hard-negative test.

The CSV gives the expected and predicted sets of carried objects for each move. A missed carry is a label in the expected set but absent from the prediction; an unintended carry is a predicted label absent from the expected set. The accompanying edges JSON records scored candidate relations. The optional `contact_plane` comparator uses a residual-clipped height plane fitted to nearby parent samples in the gravity frame, then ranks eligible parents by the absolute child-to-plane gap. A plane fit needs observed points spread in two directions. It is a local geometry baseline, not an implementation of a published end-to-end system.

## Follow-up experiments

- [Free-space evidence near RGB-D boundaries](workshop/depth_observability.md) compares matched view budgets and fusion controls on measured TUM and GraspNet depth. It scores ray evidence, not physical carries.
- [Measured-depth carry replay on two GraspNet scenes](workshop/graspnet_replay.md) reports partial static visual labels and candidate-gate coverage. It contains no lift-verified hard negative.
- [Published occupancy controls](workshop/octomap_transfer.md) runs upstream OctoMap on the same query sites and candidate images as direct depth rules.
- [Geometry references and witness pairs](workshop/geometry_reference.md) tests the view-budget effect on fitted object scans and audits a separately acquired laser reference.

## Confirmation protocol

| Question | Current evidence | Confirmation test |
| --- | --- | --- |
| Does local contact geometry recover thin supports better than boxes? | Tested on the pilot crops with measured depth; no held-out result. | Freeze thresholds and compare boxes, nearest-depth contact, and the fitted contact plane on new physical setups. |
| Can multiple views reject plausible but wrong supports? | The pilot multi-view filter did not change carry decisions. | Use visually overlapping near misses and partly hidden contacts; compare a calibrated gap verifier with fused occupancy using identical masks, depth, and poses. |
| Does the same result hold with reconstructed depth? | Unverified by the measured-depth smoke test. | Replay identical scenes and moves, replacing only measured depth with RGB-derived depth on the same view grid. |

Select setups before running the methods. Include a thin-support positive, an adjacent or visually overlapping negative, and moves of objects with no children. Obtain labels from measured gaps or a separate inspection view. Hold out entire physical setups, rather than frames from the same scene. Report false support edges at matched true-edge recall, decision coverage if a method abstains, and missed and unintended carries separately. Give each method the same masks, poses and candidate inputs for comparisons that isolate the support selector. Report measured-depth and RGB-only results separately.

### CPU pose pilot for phone footage

The optional pose pilot uses CPU SIFT and COLMAP on a static video segment. In a separate environment install `pycolmap==4.2.1`, `imageio`, `imageio-ffmpeg`, `Pillow`, `numpy`, and `tqdm`; the repository's main requirements do not install all of these. Supply a new output directory outside the repository because it contains private extracted frames:

```sh
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python -m room_explorer.phone_pose_pilot \
  --video /path/to/static-capture.mov --output /path/to/new-private-output \
  --count 85 --max-size 960 --threads 4
```

Use `--start` and `--end` to exclude sections where objects or hands move. The tool assumes one fixed camera and matches all frame pairs, which becomes expensive as frame count grows. Review `metrics.json` and the saved sparse model; registration and reprojection error do not verify pose accuracy. Monocular scale is arbitrary, and sparse points are not aligned metric depth images or evidence of contact. Do not use this output directly with the gap verifier.

For a CPU stereo feasibility check, install `opencv-python-headless` and select two static-scene image names from the same reconstruction:

```sh
python -m room_explorer.stereo_pose_probe \
  --model /path/to/private-output/sparse/0 --images /path/to/private-output/images \
  --left frame_left.jpg --right frame_right.jpg --output /path/to/new-private-stereo-output
```

This probe currently supports `SIMPLE_RADIAL` cameras and horizontal pairs with positive left disparity. It writes a rectified image, disparity array, and agreement statistics for shared sparse tracks. Specify `--num-disparities` if the default search range is too small. Sparse-track agreement is an internal consistency check, not independent ground truth; low-resolution rectification, occlusion, and unknown scale can still make an apparent contact unreliable. The disparity array is not a metric depth map and must not be fed to the frozen replay as one.

The standalone `room_explorer.camera_geometry.backproject_depth` helper accepts explicit zero-skew camera intrinsics in OpenCV's integer-pixel-center convention and, optionally, OpenCV distortion coefficients. Convert a COLMAP `SIMPLE_RADIAL` camera with `colmap_simple_radial_to_opencv` before using it with image pixel indices: its principal point shifts by half a pixel. The stereo probe also shifts COLMAP feature coordinates into OpenCV's convention. Input depth is optical-axis Z, and output units match input units; it does not estimate depth, scale, gravity, or pose. Its backprojection agrees with the frozen TUM implementation on a checked measured-depth region, and its synthetic unit tests cover pinhole and radial-distortion round trips. It is an adapter component only: the phone-data adapter and independent depth validation are still required, and the frozen TUM replay is unchanged.

### Physical-lift labels from phone footage

Record a static multiview sequence before moving any objects. In a separate lift segment, move the proposed support while keeping the supported and nearby objects visible. Record which objects actually follow and which stay behind; a lift supplies carry labels, not camera registration, metric depth, masks, or evidence that a baseline would predict a false support. Once an object is rearranged, assign a new scene-state ID and do not combine its views or labels with the earlier arrangement. A single capture and lift are a diagnostic case, not an independent multi-scene benchmark. Keep private clips and frames outside the repository, and check location metadata before sharing them.

[HoloScene](https://arxiv.org/abs/2510.05560) uses support geometry to build an editable, simulation-ready scene. [Support2Sim](https://arxiv.org/abs/2611.32727) infers intended supports and evaluates how many are realized after seating and simulation. This benchmark measures a different endpoint: whether an independently labeled object should follow one scripted edit. Neither paper's published headline numbers are a comparison for that endpoint. A head-to-head comparison would require running graph predictions on the same held-out scenes and scoring them with the same labels.

## Independent side-by-side control: UW table_small_1

Download the `table_small_1.tar` archives from the [UW RGB-D raw release](https://rgbd-dataset.cs.washington.edu/dataset/rgbd-scenes/) and the [UW aligned release](https://rgbd-dataset.cs.washington.edu/dataset/rgbd-scenes_aligned/) and store them under different filenames. The replay uses the calibration in UW's [depth conversion code](https://rgbd-dataset.cs.washington.edu/software/depthToCloud.m) and the trajectory from the aligned archive. Depth reprojection on an annotated desk patch must pass separately in both witnesses before the program writes scores.

```sh
python -m room_explorer.uw_carry_control \
  /path/to/table_small_1_raw.tar /path/to/table_small_1_aligned.tar \
  examples/uw_table_small_1_control.json /tmp/uw-carry-control.csv
```

The frozen annotations contain a cereal box, soda can, bowl, and mug independently resting on the same table. Move each object and the table in the replay. This control checks transfer to another sensor and tabletop, and can expose false carries among ordinary neighbors. It has no thin positive stack and does not replace a benchmark where an unrelated object survives the geometry candidate gate. Dataset reference: Kevin Lai, Liefeng Bo, Xiaofeng Ren, and Dieter Fox, *Detection-based Object Labeling in 3D Scenes*, ICRA 2012.

## Candidate public test data: OCID ARID20

The [TU Wien OCID archive](https://researchdata.tuwien.at/records/pcbjd-4wa12) contains RGB, 16-bit depth, instance masks and organized point clouds, with a tabletop subset that includes stacked objects. Its documented sequential stacking protocol identifies candidate scenes; it does not specify the individual support edges to score. Annotate direct support and near-miss pairs separately before seeing predictions. Do not assume the high and low streams are registered to one another. The documented OCID setup uses two camera heights. The current gap verifier needs one reference view plus at least two separated, aligned witness views of the same static arrangement. Even a complete top/bottom pair would therefore be useful for a single-view geometry baseline but would not qualify for this verifier protocol. The [UOAIS OSD demo sample](https://github.com/gist-ailab/uoais/tree/main/sample_data) ships RGB and disparity examples without the camera registrations required by the verifier. Select a calibrated source with sufficient views before downloading a full archive for gap testing.

Inventory paired inputs without extracting the archive:

```sh
python -m room_explorer.audit_ocid /path/to/OCID-dataset.tar.gz
```

For a bounded initial byte-range probe, pass `--allow-prefix` and treat the result strictly as an archive-prefix check. When capturing multiple probes, use `--capture --table <unique-name>` for each downloaded byte range so its counts stay separate. The initial probes did not yield complete tabletop RGB/depth/mask triplets, so use the full release or a per-scene source for confirmation. Do not select held-out scenes from unmatched frames, and do not count views or incremental placements of one setup as independent setups.

## Calibrated candidate scenes: GraspNet-1Billion

The official [GraspNet release](https://graspnet.net/datasets.html) provides registered RGB-D frames, instance masks and camera transforms. Its `train_4.zip` public Google download supports byte ranges. List only the matching entries or add `--output-dir` to retrieve the listed files. Example for the scene used in the alignment check:

```sh
URL='https://drive.usercontent.google.com/download?id=1e8Xy7-lFhiXk0ugPOKvHKDiGTparmx00&export=download&confirm=t'
python -m room_explorer.public_zip_range "$URL" 6803985160 \
  --budget-mib 40 --match '^scene_0096/kinect/((camK|cam0_wrt_table|camera_poses)\.npy|(rgb|depth|label)/(0064|0128|0220)\.png)$' \
  --output-dir /tmp/projection-graspnet-sample
```

Use `cam0_wrt_table @ camera_poses[frame]` as the camera-to-table transform, as in the [official GraspNet API](https://github.com/graspnet/graspnetAPI). This scene has matching RGB, measured depth, instance masks, and separated viewpoints, but the data do not directly label which contact carries weight. Scene 0096 remains an unscored candidate: a round object is visible inside a roll, but the sampled image views do not resolve whether the roll or the table supports it. Verify such contacts with independent side views or annotated object models and poses before using them as truth.

For scene 0096, the `meta` files identify the round object and roll as labels 18 and 71. We applied their released poses to the corresponding simplified meshes (`models/017` and `models/070`) and compared the posed vertices with the RGB-D points inside each instance mask. Close model-to-model vertices were within the scale of the model-to-depth fitting error, and the round object's lower vertices were below the estimated tabletop. The posed meshes do not resolve the load-bearing contact; neither contact nor gap is treated as ground truth in this case.

## Contact evidence prototype

`room_explorer.contact_evidence.classify_patch` takes depth residuals at a proposed contact patch, one row per separated camera group. A repeatable depth return behind a sample indicates free space there. A match within tolerance indicates a surface at that sample. Occluded, missing, edge-contaminated or contradictory readings stay unknown. Coverage is computed over all proposed samples, including the unknown ones. Add `--verify-gaps` to the replay command to apply this check to the local-depth candidate list and replay moves of every annotated object, including objects with no expected children. The patch uses 10 mm cells in the observed lower child footprint that overlap the candidate parent bounds, at the candidate's estimated support height. Non-reference depth views test those sites. A verified gap can veto an edge; uncertain evidence leaves baseline ranking unchanged. The edges JSON records coverage and the decision for each assessed interface. These thresholds are exploratory and the TUM examples are development crops, so neither the command nor the unit tests establish real-world false-support rejection.
