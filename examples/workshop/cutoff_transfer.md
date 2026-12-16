# Development-only cutoff selection

On Freiburg 1 desk (64 uniformly sampled reference frames), choose the two-of-four free-vote cutoff whose boundary surface disagreement is closest to two-of-two at 15 mm. Search 15–60 mm, bounded by the largest tested offset. Break ties by higher development offset detection, then the smaller cutoff. The surface-hit veto stays at 15 mm. This retrospective split-respecting check does not make the already examined confirmation captures a new prospective test.

The development target was 5.92% disagreement, and the closest candidate was 60 mm at 7.08%. Freeze that cutoff before reading the five evaluation captures' counts. On the equal-capture evaluation average the selected policy yielded 3.28% disagreement and 16.06% detection versus 7.03% and 28.69% for the baseline. The 40 mm point is a descriptive comparison on the evaluation captures, not the transferred policy.

From the repository root, using the same dependencies as the geometry-reference protocol:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python examples/workshop/cutoff_transfer.py \
  --development "$TUM/rgbd_dataset_freiburg1_desk" --out /tmp/cutoff-transfer
```

The evaluation defaults to the checked-in public anchor counts. `cutoff_development_grid.csv` includes all computed operating points for transparency, though only the stated grid qualifies for selection. `cutoff_transfer_rates.csv` reports changes from the shared baseline with 4,000 paired anchor resamples per sensor condition; directions are averaged within physical scenes before pooling, and intervals are conditional on the observed captures. `cutoff_transfer_condition_counts.csv` retains the exact sensor-direction counts.
