# Which side of a measured depth edge changes free-space decisions?

This diagnostic splits the reference surface and offset probes from the [depth observability benchmark](depth_observability.md) without changing the witness images or scoring rule. A promotion is a probe called free by four witnesses but not by the first two; a cancellation is the reverse. Both budgets require two free votes with no surface hit at 15 mm.

## Edge-side rule

The benchmark samples a 3 × 3 stencil at offsets −2, 0 and +2 pixels on each image axis. All nine reference depths must lie between 0.45 and 3.0 m. A reference site is a boundary if its stencil spans at least 35 mm. At a boundary, the center is **foreground-side** if it is within 15 mm of the stencil minimum only, **background-side** if within 15 mm of the maximum only, and **ambiguous** otherwise. The 10 and 20 mm bands test sensitivity; centers close to both endpoints remain ambiguous. Points on shifted rays inherit their reference center's side. These labels describe local measured depth ordering. They do not identify object instances, establish that the surface is physically correct, or distinguish true occlusion from sensor or pose disagreement.

A witness is clean when the projected center has all nine depths in the adjacent 3 × 3 pixel window and the window spans less than 35 mm. The residual is measured depth minus the probe's projected camera-axis depth. A clean residual above +15 mm is a free vote; an absolute residual at most 15 mm is a surface hit; a residual below −15 mm is occluded. The latter is a clean measurement but supplies neither a free vote nor a hit. Probe-level reasons at each budget are mutually exclusive: a hit veto, no hit but fewer than two admissible returns, or free. At this cutoff the admissible returns without a hit are exactly the free votes. The diagnostic keeps all probes in the denominator, including those with no admissible witness. Rates pool probes within each condition and stratum; there is no additional capture-level inference.

## Reproduce

Use the same official datasets and preprocessing as in [Depth observability](depth_observability.md). From the repository root, set `TUM` to the extracted TUM parent and `GRASPNET` to the GraspNet `scenes` directory:

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
W=examples/workshop
python "$W/edge_side_audit.py" --out /tmp/edge-side-audit \
  --tum "$TUM/rgbd_dataset_freiburg2_desk" "$TUM/rgbd_dataset_freiburg3_cabinet" \
        "$TUM/rgbd_dataset_freiburg3_long_office_household" \
  --graspnet "$GRASPNET" --frozen "$W/budget_pair_rates.csv"
```

`edge_side_audit_counts.csv` reports the numbers of probes, free calls, promotions and cancellations by condition, stencil band, and reference side for the 0 mm surfaces and pooled 20–60 mm offsets. It includes the distribution of clean witness counts at both budgets, witness-state counts for the first and added pairs, and separate witness-state counts conditional on promotion or cancellation. Within the no-hit, insufficient-vote group, `w*_no_hit_fewer_clean` and `w*_no_hit_fewer_votes` partition probes into those with fewer than two clean observations and those with at least two clean observations but insufficient free votes. `reversed` denotes cancellation. The script stops on a mismatch with any archived count for the prespecified pair or the four-view controls, separately by region and target. It also verifies that the change in free calls equals promotions minus cancellations and that eligibility and witness-state counts reconcile.

`edge_side_audit_examples.csv` is generated locally and contains each witness's projected coordinates, measured and projected depth, residual, and eligibility state. It traces the first matching foreground promotion, background promotion and foreground cancellation in the input order. These selected probes illustrate how the rule changes its decision; they do not estimate how often the mechanism occurs. No images are needed in the output or repository.
