# Quorum scaling to six views (TUM)

`quorum_scaling.py` evaluates every rule on the first n = 1..6 witnesses chosen by the frozen
selector, so each budget sees the same probes. Cutoff 15 mm. Rates weight recordings equally
within a split (development: freiburg1_desk; evaluation: the other three). Fixed q = 2 at
n = 2 and 4 reproduces `veto_gate_rates.csv` exactly.

Boundary surface disagreement, evaluation split, fixed q = 2 (paired anchor 95% intervals):

| Veto | n=2 | n=4 | n=6 | n=4 − n=2 | n=6 − n=2 |
|---|---|---|---|---|---|
| clean (frozen) | 6.93 | 12.31 | 12.26 | +5.39 (4.27, 6.62) | +5.33 (4.20, 6.53) |
| center | 6.93 | 10.41 | 9.32 | +3.48 (2.42, 4.68) | +2.39 (1.35, 3.51) |
| neighbor | 4.59 | 5.22 | 3.87 | +0.64 (−0.23, 1.64) | −0.72 (−1.49, 0.13) |

Other rules at n = 6 (boundary disagreement / detection): majority q with clean veto 8.15 / 42.15;
majority q with neighbor veto 2.93 / 29.83; unanimity with clean veto 1.07 / 13.01; signed count
(votes − center hits ≥ 1) 27.24 / 72.58. On the development recording the neighborhood veto
reduces but does not remove the growth (+8.91 → +3.76 pp at n = 4).

The independent-witness model (dashed in `paper/fig_views.svg`) uses per-witness veto rate h and
free-vote rate among non-vetoing witnesses v: P(free) = (1 − h)^n · P(Bin(n, v) ≥ 2).

```sh
PYTHONPATH=. python examples/workshop/quorum_scaling.py --tum $TUM/rgbd_dataset_freiburg1_desk \
  $TUM/rgbd_dataset_freiburg2_desk $TUM/rgbd_dataset_freiburg3_cabinet \
  $TUM/rgbd_dataset_freiburg3_long_office_household --out examples/workshop/quorum_scaling
```
