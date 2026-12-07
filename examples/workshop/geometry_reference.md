# Geometry checks and paired view budgets for free-space decisions

This companion to [the depth observability benchmark](depth_observability.md) asks whether the same fixed two-vote rule changes when (1) the initial two views are varied while the four-view set is fixed, and (2) the reference anchor is replaced by separately acquired geometric information. See also the [upstream OctoMap comparator](octomap_transfer.md). These are geometric proxy evaluations, not tests of whether an object follows a physical lift or whether a projected interface helps users.

## Main results

Over the five original sensor-reference captures, the four-view boundary rate exceeded the entire range over the six two-view subsets in each capture. In three [HILO](https://doi.org/10.1016/j.dib.2026.112450) scenes, the four-view rate was inside that range in two scenes. The same 15 mm rule can gain a free call when new witnesses provide missing free votes, or lose one when a new witness returns a surface hit. On identical queries the net change must equal the rate of gains minus losses. The reproduction asserts this relationship and checks both original totals against the prior experiment.

| HILO scene | Mesh boundary false-free, symmetric pair | Mesh boundary false-free, four views | Offset detection, pair | Offset detection, four views |
| --- | ---: | ---: | ---: | ---: |
| 00 | 14.31% | 10.87% | 84.40% | 83.71% |
| 13 | 12.18% | 12.35% | 76.90% | 83.52% |
| 48 | 11.03% | 18.03% | 53.34% | 76.98% |

The HILO reference is the first ray intersection with the released separately scanned object meshes in their **fitted** poses. Only object meshes are used, so missing scene surfaces and pose error can affect an apparent boundary, and this is not independent millimetre-scale ground truth. Three reference views, at arcs 2, 4, and 6, were checked in each scene. Interior discrepancies had medians of 4.1–9.7 mm across the nine checked views. The balanced pair is at ±45° relative to its anchor; the four-view set adds ±90° at the same elevation. We define a boundary by either a neighboring ray with no object hit or a local depth span ≥35 mm. Positive probes are 20, 30, 40, or 60 mm ahead of the reference mesh along optical-axis depth. The two HILO and sensor-reference strata have intentionally different definitions and are not pooled for a headline rate.

The [Bonn RGB-D lab](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/) supplies a separately acquired Leica scan aligned by surveyed targets. We projected the released 1 mm subsampled point cloud, with no hole filling or alignment refinement against RGB-D. The median across the ten per-frame median absolute interior discrepancies was 32 mm, so we did not treat it as a validated 15 mm boundary reference. A coarse test retained 3,554 scanner surface sites and paired 120 mm forward probes with consistent support from projected scanner returns in both witness views. On those selected sites, at a common 60 mm cutoff the two-vote rule falsely called 0.14% of surfaces free and detected 61.25% of offsets; mean projective fusion yielded 1.52% and 89.62%. Default-cutoff OctoMap yielded 43.13% false-free and 76.39% detection on the same sites (10 mm grid, stride four, two views). That comparison uses different score cutoffs, one room, and selected scanner proxies. It neither proves continuous free space nor compares methods at matched error rates.

## Foreground guard sensitivity

Inspired by the conservative neighborhood minimum in [IDSet-3D](https://arxiv.org/abs/2611.40685), we required a proposed free-space vote to also clear the nearest valid return in a native 3×3 or 5×5 pixel neighborhood. Center-depth quality, the 15 mm tolerance and the rule for surface conflicts remained unchanged. The center-only configuration reproduced all 80 matched query/decision totals against previous sensor and mesh runs. The 5×5 guard reduced four-view boundary false-free rates in the five sensor-reference captures from 12.8% to 9.6%, and offset detection from 44.0% to 38.1%. At two views the guarded false-free rate was 4.3%. Using a complete-window requirement alone gave 12.1% and 42.0% with four views, so the error reduction does not require dropping windows with missing neighbors. These are fixed-cutoff comparisons, not a claim of better detection at the same false-free rate. Full per-capture detections and query counts are in `boundary_guard_rates.csv`.

## Reproduce

Run from the repository root. Install NumPy, SciPy, Pillow, pandas, and tqdm. HILO rendering also uses `trimesh` and `embreex`. The scripts qualify the downloaded public data locally; adhere to the source dataset terms. No scans, sensor recordings, or posed meshes are checked in.

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
W=examples/workshop
R=/tmp/projection-geometry
mkdir -p "$R/bonn"
python "$W/hilo_extract.py" "$R/hilo" --budget-mib 200
python "$W/hilo_observability.py" "$R/hilo/HILO_Dataset" "$R/hilo_scores"
python "$W/hilo_summary.py" "$R/hilo_scores/probe_counts.csv" "$R/hilo_scores/scene_rates.csv"
python "$W/hilo_shared_reference.py" "$R/hilo/HILO_Dataset" "$R/hilo_shared_reference" \
  --frozen-counts "$R/hilo_scores/probe_counts.csv"

# TUM and GRASPNET are the directories named in depth_observability.md.
python "$W/budget_selection_ablation.py" --refs 64 \
  --tum "$TUM/rgbd_dataset_freiburg2_desk" "$TUM/rgbd_dataset_freiburg3_cabinet" \
        "$TUM/rgbd_dataset_freiburg3_long_office_household" \
  --graspnet "$GRASPNET" --out "$R/budget_pairs.csv"
# Optionally pass --reference-counts /path/to/summary/by_distance.csv to check the frozen results.
python "$W/vote_tradeoff.py" \
  --tum "$TUM/rgbd_dataset_freiburg2_desk" "$TUM/rgbd_dataset_freiburg3_cabinet" \
        "$TUM/rgbd_dataset_freiburg3_long_office_household" \
  --graspnet "$GRASPNET" --frozen "$W/budget_pair_rates.csv" --out "$R/vote_tradeoff"
# Requires Matplotlib. The output can also be .pdf or .svg.
python "$W/plot_vote_tradeoff.py" "$R/vote_tradeoff/vote_tradeoff_rates.csv" "$R/vote_tradeoff.png"
python "$W/boundary_guard.py" --refs 64 \
  --tum "$TUM/rgbd_dataset_freiburg2_desk" "$TUM/rgbd_dataset_freiburg3_cabinet" \
        "$TUM/rgbd_dataset_freiburg3_long_office_household" \
  --graspnet "$GRASPNET" --hilo "$R/hilo/HILO_Dataset" --out "$R/guard.csv"
python "$W/check_boundary_guard.py" "$R/guard.csv" "$R/budget_pairs.csv" "$R/hilo_scores/probe_counts.csv"

python "$W/reference_bonn_fetch.py" --output "$R/bonn"
curl -fL -o "$R/bonn/groundtruth_1mm_section.zip" \
  https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/rgbd_bonn_groundtruth_1mm_section.zip
python "$W/reference_bonn_validate.py" --root "$R/bonn"
python "$W/reference_bonn_coarse.py" --root "$R/bonn"
# After the upstream OctoMap reproduction (also install opencv-python-headless):
python "$W/octomap_bonn_observability.py" "$R/bonn" /tmp/workshop_octomap_probe.so \
  /tmp/occupancy_stride_4/occupancy_development_cutoffs.csv "$R/bonn_octomap"
```

At 15 mm, two of two gave 7.03% boundary surface reference disagreement and 28.69% boundary offset detection; two of four gave 12.76% and 43.98%; three of four gave 6.67% and 30.28%; four of four gave 3.16% and 17.29%. These are equal-capture averages across three TUM recordings and two GraspNet scenes, with sensor directions averaged within each GraspNet scene. The bootstrap resamples anchors jointly across rules within each sensor condition (4,000 draws, fixed seed); its intervals describe anchor-sampling sensitivity conditional on these captures, not performance on new scenes. The paired disagreement interval for three of four versus two of two is −1.31 to +0.49 percentage points. The threshold sweep holds the 15 mm surface-hit veto fixed and uses the same probes across rules. The 15 mm counts must reproduce all four vote policies in `budget_pair_rates.csv` before outputs are saved.

Independently reproduce the paired transitions, per-capture and leave-one-capture-out comparisons, and all bootstrap intervals from the checked-in count tables (no image downloads):

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python examples/workshop/paper_checks.py --out /tmp/projection-paper-checks
```

The compressed anchor table contains only treated probe and decision counts for the public TUM and GraspNet conditions. Other CSVs ending in `rates`, `counts`, or `audit` contain aggregate counts or alignment summaries. HILO scene geometry and Bonn laser projections should be considered independent of one another; this benchmark does not fit one source to the other.
