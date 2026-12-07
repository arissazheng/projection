# When more depth views hurt: Free-space evidence near RGB-D boundaries

This empirical study tests a component of support editing. Given a proposed 3D point, can several measured depth views reliably show that it is in free space? A free-space call on an actual surface could veto a valid support. The benchmark tests measured-ray consistency and does not measure physical contact or lift outcomes.

## Main result

We fixed a 15 mm tolerance and tested three new TUM RGB-D recordings and two GraspNet physical setups. The TUM Freiburg 1 desk sequence was used for development. For GraspNet we evaluated both directions of Kinect–RealSense transfer and averaged them within each setup. In the table below each of the five confirmation captures has equal weight. Surface false-free rate uses 0 mm reference points. Detection uses offsets of 20, 30, 40 and 60 mm toward the reference camera, measured along its optical-axis depth coordinate. All requested queries stay in the denominator, including queries on which the rule cannot act.

| Method | Interior false-free | Interior detection | Boundary false-free | Boundary detection |
| --- | ---: | ---: | ---: | ---: |
| First selected view | 7.0% | 76.4% | 16.7% | 45.8% |
| Any clean view | 18.6% | 89.7% | 38.3% | 73.4% |
| Mean projective fusion | 7.8% | 85.6% | 30.6% | 68.9% |
| Median projective fusion | 7.6% | 85.3% | 29.5% | 68.1% |
| Two clean views, no surface hit | 2.2% | 69.5% | 12.8% | 44.0% |

The multi-view methods use the same four candidate images. Mean and median are pointwise signed-distance fusion controls, not complete TSDF reconstruction systems. Queries at discontinuities are defined by at least 35 mm depth spread in a small reference stencil. In the same conservative rule, increasing the candidate budget from two to four raised boundary detection from 28.7% to 44.0% and raised boundary false-free calls from 7.0% to 12.8%. The error increased on all five captures near boundaries, while decreasing on smooth interiors. A confidence filter using two additional reference-check views retained only 2.2–10.6% of boundary surface points across capture/sensor conditions; the budget difference was smaller on that easier subset. No method met an illustrative 0.5% surface false-free constraint on development boundary queries in the tested 5–80 mm threshold grid.

Patch aggregation did not eliminate the trade-off. The frozen nine-site patch rule (two clean views per free site, at least 75% free, and no contact site) returned 3.38% false-free calls among 11,417 pooled boundary-mixed surface tiles, compared with 11.89% for mean projective fusion. Detection on 20–60 mm offset tiles was 35.0% versus 57.5%. Requiring all nine sites to agree in both extra check views retained only one boundary surface tile. This stricter subset cannot establish patch specificity. Tiles may include different physical surfaces and are not instrumented planar contacts. The [separate GraspNet replay](graspnet_replay.md) uses static visual labels and does not establish a carry benefit either.

## Reproduce

Use Python with NumPy, SciPy, Pillow, pandas and tqdm. Keep data outside Git. Download official [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) archives for Freiburg 1 `desk`, Freiburg 2 `desk`, and Freiburg 3 `cabinet` and `long_office_household`. Each extracted root should have its official `rgbd_dataset_*` name and include `depth.txt`, `groundtruth.txt`, and the `depth/` PNG files. Depth is encoded in 1/5000 m units. Use the [recommended nominal intrinsics](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats) for the main evaluation and run the session-intrinsics alternative as a sensitivity check.

For [GraspNet](https://graspnet.net/datasets.html), use scenes `0017` and `0114`, both `kinect` and `realsense`. Required frame IDs are 0000, 0032, 0064, 0096, 0128, 0160, 0192, and 0220. Extract `depth/`, `meta/` and `label/` for these frames, plus `cam0_wrt_table.npy` and `camera_poses.npy` in each sensor directory. The metadata supplies each sensor's focal lengths and depth scale. The code checks tabletop reprojection into the nearest cross-sensor view before evaluating its witness set. Follow the source datasets' use and redistribution terms.

From the repository root, set `TUM` to the extracted TUM parent and `GRASPNET` to the GraspNet `scenes` directory. This protocol uses 64 candidate anchor frames per TUM recording.

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
W=examples/workshop
R=/tmp/depth-observability
mkdir -p "$R"
python "$W/depth_observability.py" --refs 64 --out "$R/development" \
  --scene development "$TUM/rgbd_dataset_freiburg1_desk"

for calibration in nominal session; do
  python "$W/depth_observability.py" --refs 64 --calibration "$calibration" --out "$R/$calibration" \
    --scene confirmation "$TUM/rgbd_dataset_freiburg2_desk" \
    --scene confirmation "$TUM/rgbd_dataset_freiburg3_cabinet" \
    --scene confirmation "$TUM/rgbd_dataset_freiburg3_long_office_household"
done
python "$W/cross_sensor_observability.py" "$GRASPNET" --out "$R/graspnet"
python "$W/summarize_observability.py" --out "$R/summary" \
  "$R/development/probe_counts.csv" "$R/nominal/probe_counts.csv" \
  "$R/session/probe_counts.csv" "$R/graspnet/probe_counts.csv"
python "$W/observability_sensitivity.py" "$R/summary/selected_policies.csv" "$R/summary/sensitivity.csv"
python "$W/patch_observability.py" --refs 64 --out "$R/patches" --graspnet "$GRASPNET" \
  --tum "$TUM/rgbd_dataset_freiburg2_desk" "$TUM/rgbd_dataset_freiburg3_cabinet" \
  "$TUM/rgbd_dataset_freiburg3_long_office_household"
```

The checked-in `depth_selected_policies.csv`, `depth_sensitivity.csv`, and `depth_patch_counts.csv` contain aggregate counts and rates. Individual pixels, frames, and scene-model data are not included. The setup count, not the ray count, limits generalization. Sensor errors can affect the held-out reference as well as the witness images. Ray offsets are defined by a measured surface, and should not be read as independent measurements of physical object gaps.
