# Which witness readings may veto a free-space call?

The frozen two-vote rule uses one smoothness gate for both kinds of evidence. A witness lookup counts as a free vote, or as a surface hit that vetoes, only if its 3 × 3 neighborhood is valid and spans less than 35 mm. At a depth edge, this gate can disqualify a witness that sees the queried surface. This ablation keeps free votes unchanged (clean neighborhood, residual above the cutoff) and relaxes only the veto:

| Veto gate | A witness vetoes when |
| --- | --- |
| `clean` (frozen) | its clean center return is within ±15 mm of the query |
| `center` | its valid center return is within ±15 mm, clean or not |
| `neighbor` | any valid return in its 3 × 3 lookup neighborhood is within ±15 mm of the query depth |

The `center` variant replicates `asymmetric_veto_audit.py` on the three TUM evaluation recordings: both give a +3.48 pp TUM-only boundary budget effect. The `neighbor` variant was proposed after the evaluation results were inspected, so the evaluation recordings are not a prospective test of it. Freiburg 1 desk, the development recording, is reported separately and shows the same direction. GraspNet and HILO were not rerun.

## Results (TUM, three evaluation recordings, equal weight, 15 mm)

| Contrast | Boundary disagreement (pp) | Boundary detection (pp) |
| --- | ---: | ---: |
| 2 of 4 minus 2 of 2, frozen veto | +5.39 (4.27 to 6.62) | +15.04 (13.74 to 16.46) |
| 2 of 4 minus 2 of 2, center veto | +3.48 (2.42 to 4.68) | +12.81 (11.52 to 14.25) |
| 2 of 4 minus 2 of 2, neighborhood veto | +0.64 (−0.23 to 1.64) | +7.24 (5.91 to 8.65) |
| Neighborhood 2 of 4 minus frozen 2 of 2 | −1.71 (−2.67 to −0.61) | +2.08 (0.58 to 3.63) |

Intervals are paired 95% anchor resamples within recording, conditional on these recordings. `veto_gate_contrasts.csv` also gives interior contrasts. In interiors, the neighborhood veto lowers both disagreement and detection.

`veto_gate_frontier.csv` compares each relaxed-veto policy at 15 mm with the frozen gate's operating envelope. The envelope is the best frozen detection among all four vote rules and seven cutoffs (15–60 mm) at no higher disagreement, with no interpolation. On evaluation, the neighborhood veto gains detection at matched disagreement for 2 of 4 (+4.2 pp boundary, +7.9 pp interior), 3 of 4 (+6.9, +8.7) and 4 of 4 (+1.6, +10.6). For 2 of 2 it ties at boundaries (−0.1 pp) and gains 2.2 pp in interiors. Development shows gains for all eight rule/region pairs (+1.8 to +10.4 pp).

These are rates of agreement with the reference sensor, not physical error. A neighborhood return near the query depth can come from an adjacent surface.

## Reproduce

Download the four TUM recordings named in [the depth observability guide](depth_observability.md). Only `depth/`, `depth.txt` and `groundtruth.txt` are read. From the repository root:

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
W=examples/workshop
for s in freiburg2_desk freiburg3_cabinet freiburg3_long_office_household; do
  python "$W/veto_gate_ablation.py" --tum "$TUM/rgbd_dataset_$s" \
    --check "$W/budget_pair_rates.csv" --out "/tmp/veto/$s.csv"
done
python "$W/veto_gate_ablation.py" --tum "$TUM/rgbd_dataset_freiburg1_desk" --out /tmp/veto/dev/freiburg1_desk.csv
```

Each run asserts that the frozen gate reproduces the published first-pair counts exactly (16 per evaluation recording). `veto_gate_anchor_counts.csv.gz` holds the merged per-anchor counts (`split` = development/evaluation). From those counts, `veto_gate_summary.py` writes the rates, frontier and contrast tables:

```sh
python examples/workshop/veto_gate_summary.py \
  examples/workshop/veto_gate_anchor_counts.csv.gz examples/workshop/veto_gate_rates.csv
```
