# HILO reference-depth comparison: Table 4 protocol

## Reference points and boundary masks

Use scenes `scene_00_s0_c1`, `scene_13_s0_c1`, and `scene_48_s0_c1` from the public [HILO dataset](https://doi.org/10.1016/j.dib.2026.112450). Use the eight cameras at elevation image index 7; use arcs 2, 4 and 6 as reference views. Use the supplied undistorted depth, depth intrinsics for the appropriate arc group, and released camera and object poses. Convert mesh vertices, translations, and measured depth from millimetres to metres. Place the simplified, separately scanned object meshes in their released fitted poses and render the first object hit as camera optical-axis depth, using zero for no hit. Do not include table/background geometry, fill holes, or refine registration against witnesses.

In each anchor, sample every fourth pixel in both axes starting at row and column 12, with exclusive stops at image height and width minus 12. Retain rendered depths in [0.25, 2.50] m. On this mesh-native grid use a nine-point stencil with Cartesian offsets from {−2, 0, +2} px. A mesh boundary has any zero rendered stencil depth or a rendered depth span at least 35 mm. Use its complement to qualify the anchor: require at least 100 interior grid sites, a median absolute sensor–mesh center gap at most 20 mm across those sites (including missing measured centers as zero for this median), and at least 65% with a positive measured center and a gap at most 30 mm.

A ray is shared if its measured center depth is also in [0.25, 2.50] m. Table 4 further requires all nine measured stencil depths in [0.45, 3.00] m. A sensor boundary has measured stencil depth span at least 35 mm. Evaluate the two boundary masks separately; they can overlap and have different denominators. For each mask use the same included pixels for both reference columns, placing one 0 mm probe at the rendered depth and one at measured depth along each included ray. Equal pixel coordinates do not guarantee the same physical surface. Only the shared pixel, mask, and selected witness camera IDs are held fixed; changing depth changes the 3D point and can change its projected pixels and clean votes.

## Witness decision and aggregation

In arc-modulo-8 order use +1 and −1 (±45°) for the two-view rule; add +2 and −2 (±90°) for the four-view rule. Reproject each probe into the original measured-depth image of each witness. Use nearest rounded integer coordinates (`np.rint`) and require positive projected depth and a one-pixel image margin. A witness is clean if all depths in the contiguous 3×3 patch are positive and their span is strictly below 35 mm. For clean witnesses define the residual as measured center minus projected 3D optical-axis depth. A residual above 15 mm is a free vote; an absolute residual at most 15 mm is a surface hit. The rule calls a probe free when at least two clean witnesses vote free and none return a clean surface hit.

For each scene, mask and reference depth, sum the free decisions and denominator across anchor arcs. The reported change in percentage points is 100 × (four-view free count − two-view free count) / paired ray count. The net count also equals newly free minus no-longer-free. The crossed contrast is the sensor-reference change minus the mesh-reference change for the same mask and population. The denominator counts anchor-pixel probes, not distinct physical surfaces.

## Agreement sensitivity and reproduction

Apply the inclusive absolute center-depth difference cutoff of 15 mm to the Table 4 population, keeping both reference columns and the two precomputed masks on the resulting paired subset. Report the fraction retained within each original mask and quantiles of absolute optical-axis center-depth gaps (linear interpolation), pooling ray-level gaps within scenes. Also report the broader shared-center coverage before the complete measured-stencil restriction. Leave out one anchor arc at a time and recompute the count-weighted contrast over the other two arcs. The minimum and maximum over the three omissions describe sensitivity to these anchors, not a confidence interval; the witness cameras overlap. Depth agreement is a selection criterion only and cannot establish either source as millimetre-scale ground truth. Use “reference disagreement” for a free call at an unshifted reference probe.

Run from the repository root. Obtain the public HILO subset as described in `examples/workshop/geometry_reference.md`. Set `HILO` to the extracted `HILO_Dataset` directory, and `R` to a writable results directory. Dependencies are the same as in the existing HILO workflow (NumPy, pandas, SciPy, Pillow, tqdm, trimesh and embreex).

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
W=examples/workshop
python "$W/hilo_observability.py" "$HILO" "$R/hilo_scores"
python "$W/hilo_shared_reference.py" "$HILO" "$R/hilo_shared_reference" \
  --frozen-counts "$R/hilo_scores/probe_counts.csv"
python "$W/hilo_agreement_review.py" "$HILO" "$R/hilo_review" \
  --frozen-counts "$R/hilo_scores/probe_counts.csv" \
  --shared-counts "$R/hilo_shared_reference/anchor_counts.csv"
```

The review asserts equality with the frozen mesh query and free counts and with every original shared-reference count column before writing summaries. `arc_counts.csv` contains scene, anchor, population, mask, reference type, and decision counts. `gap_quantiles.csv` contains only aggregate coverage and gap quantiles. `leave_one_arc_out.csv` lists all pooled and two-arc estimates; `table4_agreement.csv` gives the pooled estimates alongside the ranges. No source depth, mesh payloads, or individual probe coordinates are included.
