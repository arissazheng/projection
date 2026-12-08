# Veto window and tolerance ablation

Question: is the 3 × 3, ±15 mm neighborhood veto a tuned peak, or does any spatial veto fix the trend?

Setup: TUM RGB-D, 64 anchors per recording. Development uses freiburg1_desk; evaluation uses fr2_desk, fr3_cabinet and fr3_long_office_household, weighted equally.
- Free votes are unchanged: a clean 3 × 3 neighborhood and a residual above 15 mm.
- Only the veto varies. Any valid witness pixel in a k × k window whose depth is within ±tol of the probe depth cancels the free call. The 1 × 1 window is the any-center-hit veto.
- Quorum is fixed at q = 2 over the first n witnesses.
- Disagreement is the free rate at reference-surface probes. Detection is the free rate at probes 20–60 mm in front.

Script: `veto_window_ablation.py`. Outputs: `veto_window_rates.csv`, `veto_window_contrasts.csv` (paired anchor bootstrap, 2000 draws) and `veto_window_anchor_counts.csv.gz`.

As a check, the 3 × 3 / 15 mm cell reproduces the neighbor gate in `quorum_scaling_rates.csv` (4.59 → 5.22 → 3.87), and the 1 × 1 / 15 mm cell reproduces the center gate (+3.48 at n = 4).

## Evaluation boundary: change in disagreement from n = 2 (points, 95% interval)

| window | tol | n = 4 | n = 6 |
|---|---|---|---|
| 1 × 1 | 10 | +6.71 (5.51, 8.04) | +6.83 (5.66, 8.14) |
| 1 × 1 | 15 | +3.48 (2.41, 4.69) | +2.39 (1.40, 3.48) |
| 1 × 1 | 25 | +1.42 (0.56, 2.45) | +0.45 (−0.33, 1.30) |
| 3 × 3 | 10 | +1.81 (0.85, 2.90) | +0.51 (−0.34, 1.42) |
| 3 × 3 | 15 | +0.64 (−0.25, 1.65) | −0.72 (−1.50, 0.11) |
| 3 × 3 | 25 | +0.03 (−0.67, 0.90) | −0.92 (−1.54, −0.24) |
| 5 × 5 | 10 | +0.37 (−0.40, 1.34) | −0.67 (−1.35, 0.06) |
| 5 × 5 | 15 | −0.02 (−0.72, 0.87) | −0.95 (−1.63, −0.29) |
| 7 × 7 | 10 | +0.07 (−0.53, 0.84) | −0.67 (−1.26, −0.07) |
| 7 × 7 | 15 | −0.01 (−0.58, 0.69) | −0.66 (−1.23, −0.15) |

## Evaluation rates at n = 6 (detection / disagreement, %)

| window | tol | boundary | interior |
|---|---|---|---|
| 1 × 1 | 15 | 46.2 / 9.32 | 68.8 / 1.54 |
| 1 × 1 | 25 | 32.3 / 4.70 | 48.1 / 0.49 |
| 3 × 3 | 10 | 40.6 / 5.78 | 70.4 / 1.28 |
| 3 × 3 | 15 | 34.1 / 3.87 | 60.4 / 0.63 |
| 5 × 5 | 10 | 31.6 / 2.81 | 63.1 / 0.57 |
| 5 × 5 | 15 | 26.0 / 1.87 | 53.0 / 0.30 |
| 7 × 7 | 15 | 19.9 / 1.04 | 46.4 / 0.15 |

## Reading

1. **Spatial support, not depth tolerance, removes the increase.**
   - With a 1 × 1 window, disagreement still rises with n at 10 and 15 mm. Only a 25 mm tolerance flattens it, and that tolerance also cuts interior detection to 48%.
   - Every window of 3 × 3 or larger stops the rise at every tolerance tried, except 3 × 3 at 10 mm at n = 4 (+1.81).
2. **3 × 3 / 15 mm is not a tuned peak.**
   - Larger windows and wider tolerances trade detection for lower disagreement along a smooth frontier, and the trend fix holds across that frontier.
   - 5 × 5 / 10 mm sits close to 3 × 3 / 15 mm: interior detection 63.1 vs 60.4 and interior disagreement 0.57 vs 0.63 at n = 6. Choosing among them is an operating-point decision, not a fix-or-no-fix one.
   - The 3 × 3 window was fixed before this ablation because it matches the lookup neighborhood the free vote already reads.
3. **The development recording still shows the rise.** With 3 × 3 / 15 mm on fr1 desk, disagreement goes 4.81 → 8.57 → 8.26; with 7 × 7 / 15 mm it goes 2.01 → 3.60 → 3.33. Larger windows shrink the rise but do not remove it there, consistent with the quorum-scaling result.
