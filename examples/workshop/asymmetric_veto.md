# Asymmetric hit veto at depth boundaries

The held-out replay uses the original sampled TUM and GraspNet anchors, four witness views, 15 mm tolerance, query regions, and denominators. It requires the same clean neighborhoods for free votes in both variants. Only the hit condition changes: the original rule requires a clean 3 × 3 neighborhood for a hit, whereas the asymmetric rule lets any finite residual from a valid center lookup within ±15 mm veto. A valid center is inside the original lookup margin, has positive witness depth and represents a point in front of that camera. The two-of-two decision is invariant because both views must vote free and therefore cannot also supply a hit.

For each anchor the number of removed four-view calls must equal blocked promotions plus extra cancellations, and both frozen baseline counts must reproduce the first-pair archive exactly before outputs are saved. GraspNet sensor directions are averaged within each scene before the five captures receive equal weight. The intervals are conditional on these captures and resample anchors within sensor condition with shared draws across policies.

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
W=examples/workshop
python "$W/asymmetric_veto_audit.py" \
  --tum "$TUM/rgbd_dataset_freiburg2_desk" "$TUM/rgbd_dataset_freiburg3_cabinet" \
        "$TUM/rgbd_dataset_freiburg3_long_office_household" \
  --graspnet "$GRASPNET" --out /tmp/asymmetric-veto
```

`asymmetric_veto_rates.csv` contains per-capture and equal-capture contrasts; `asymmetric_veto_anchor_counts.csv` permits independent interval checking. The boundary disagreement increase drops from +5.73 to +4.59 pp and remains positive in all five captures; offset detection gains drop from +15.29 to +13.55 pp. This controlled ablation does not certify any hit in an unclean neighborhood as physically correct.

`crosscheck_boundary_surface.csv` separately reports the original clean-hit rule on probes passing both independent check views. From a regenerated `by_distance.csv` (see the depth observability protocol), filter to the confirmation split, primary nominal/native calibration, boundary, 0 mm offsets, cross-checked reference, `two_clean_no_hit`, and 15 mm. Pivot `queries` and `free` by sensor condition and view count. The three TUM captures give an equal-capture change of −0.09 pp; one RealSense-reference direction changes from two to three calls among twelve retained sites.
