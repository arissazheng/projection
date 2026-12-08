# Multi-view voting / quorum rules for free-space and consistency in depth-map fusion and MVS

Scope note: this session's network allowed GitHub raw source and web search, but blocked direct PDF fetches from paulmerrell.org, mordohai.github.io, cvg-pub.inf.ethz.ch, arxiv.org, graphics.stanford.edu and semanticscholar.org. Code defaults below were read directly from source files on GitHub (verified). Paper-level details for Merrell 2007, Gipuma, Curless & Levoy, and the evidential-grid papers come from search-result excerpts of the primary papers, not full-text reads, and are marked as such. Items I could only recall from memory are put in Gaps, not in Cited Findings.

Our rule, for comparison: "free" if >= q of n witnesses see depth more than tau behind the query, AND no witness with a smooth 3x3 neighborhood (span < 35 mm) sees depth within +/-15 mm (any-hit veto). Observation: with q = 2 fixed, going from n = 2 to n = 4 increases false "free" at depth discontinuities.

## Q1. Merrell et al. ICCV 2007: stability-based and confidence-based fusion

### Takeaway
Merrell's stability-based fusion is the closest published relative of our rule: per-pixel it counts occlusions (support for "the surface is further") against free-space violations (evidence that the candidate lies in space another view saw as empty), and accepts the closest candidate whose signed count is non-negative. It is a *difference of counts*, not a fixed k-of-n quorum, and has no smoothness-gated veto. I could not read the full PDF, so the exact support-region and confidence-threshold definitions are unverified.

### Cited Findings
- The paper presents two formulations: a "rigorous formulation based on the notion of stability of a depth estimate", which "aims to determine the validity of a depth estimate by rendering multiple depth maps into the reference view", and "an approximate alternative formulation that selects and validates only one hypothesis based on confidence"; both run at up to 25 fps. — [Merrell et al. 2007, abstract via mlanthology](https://mlanthology.org/iccv/2007/merrell2007iccv-real/); [PDF mirror (not fetchable here)](https://cvg-pub.inf.ethz.ch/WebBIB/papers/2007/MerrellICCV07.pdf)
- Definition (excerpt): "The stability of a point S(x) is defined as the number of depth maps that occlude F̂(x) minus the number of free-space violations." — [Merrell 2007 PDF (search excerpt)](https://cvg-pub.inf.ethz.ch/WebBIB/papers/2007/MerrellICCV07.pdf)
- Asymmetry of where each count is tested (excerpt): "Occlusions are defined on the rays of the reference view, but free space violations are defined on the rays of the other depth maps." — [Merrell 2007 PDF (search excerpt)](https://mordohai.github.io/public/Merrell_DepthMapFusion07.pdf)
- The paper's worked example finds "a free-space violation and two occlusions" for a candidate (so stability = +1, positive). — [Merrell 2007 PDF (search excerpt)](https://cvg-pub.inf.ethz.ch/WebBIB/papers/2007/MerrellICCV07.pdf)
- A later paper that reuses the method describes it as counting agreeing and disagreeing depth candidates and keeping the closest depth with non-negative stability ("the stability value is obtained by counting the number of depth candidates that agree with the current candidate"). — [Fast and Accurate Depth Estimation from Sparse Light Fields, arXiv 1812.06856 (search excerpt)](https://arxiv.org/pdf/1812.06856)
- The paper mentions a special treatment "When a free-space violation occurs outside the support region" (the exact support condition was not visible in excerpts). — [Merrell 2007 PDF (search excerpt)](https://cvg-pub.inf.ethz.ch/WebBIB/papers/2007/MerrellICCV07.pdf)
- Confidence-based (excerpt): "If a new estimate violates the free space of the previous fused depth maps, the new estimate is rejected." — [Merrell 2007 PDF (search excerpt)](https://cvg-pub.inf.ethz.ch/WebBIB/papers/2007/MerrellICCV07.pdf)
- Stability-based fusion is "more robust and produces slightly more accurate results" but "significantly slower than confidence-based fusion"; rendering cost grows O(N^2) in the number of depth maps. — [Merrell 2007 PDF (search excerpts)](https://cvg-pub.inf.ethz.ch/WebBIB/papers/2007/MerrellICCV07.pdf)
- A derivative patent building on Merrell's approach sets the confidence threshold C_thres to 1/3 of the total number of input depth estimates and normalises matching costs with sigma = 120 — this is a secondary source and NOT verified as Merrell's own value. — [US patent 9117295, "Refinement of depth maps by fusion of multiple estimates"](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9117295)
- V-FUSE (2023) re-uses Merrell's occlusion / free-space-violation concepts as sigmoid-encoded channels inside a learned volumetric fusion network. — [V-FUSE, arXiv 2308.08715 (search excerpt)](https://arxiv.org/html/2308.08715)

### Inferences
- Merrell's stability is "support minus contradiction" with acceptance at >= 0, so adding witnesses adds to *both* sides of the ledger. Our rule instead requires q "behind" votes and lets a single smooth "hit" veto; it is a lexicographic (veto-first) combination rather than a signed sum. The underlying vocabulary (occlusion vs free-space violation along other views' rays) is the same, so our rule is a variant of a known design, not a new concept.
- Merrell's stability rule, read as a sum, is *self-normalising* in n (a single extra contradicting view can cancel an extra supporting view), whereas a fixed q = 2 quorum is not. This is a direct, citable contrast for the n = 2 -> 4 effect we observed.

### Gaps
- Exact support-region definition, the epsilon depth tolerance, the confidence formula and C_thres in Merrell 2007 could not be verified (PDF hosts blocked). The 1/3-of-N threshold comes only from a derivative patent.

## Q2. MVS geometric-consistency filtering (COLMAP, Gipuma/Fusibile, ACMM/ACMP, MVSNet, CasMVSNet)

### Takeaway
Every MVS pipeline checked uses a *fixed* minimum count of consistent source views (typically 2-3, CasMVSNet uses 5), with a per-view test of reprojection error (1-2 px) and relative depth error (1%) and often a normal-angle test. None scales the count with the number of available views, and none uses free-space/negative evidence: these rules only accumulate positive agreement for keeping a surface point, the opposite polarity to our "free" decision.

### Cited Findings
- COLMAP `StereoFusionOptions` defaults: `min_num_pixels = 5` ("Minimum number of fused pixels to produce a point"), `max_num_pixels = 10000`, `max_traversal_depth = 100`, `max_reproj_error = 2.0` (px), `max_depth_error = 0.01` (relative), `max_normal_error = 10.0` (deg), `check_num_images = 50`. — [colmap/src/colmap/mvs/fusion.h](https://github.com/colmap/colmap/blob/main/src/colmap/mvs/fusion.h)
- COLMAP PatchMatch filtering defaults: `filter_min_num_consistent = 2` ("Minimum number of source images have to be consistent for pixel not to be filtered"), `filter_geom_consistency_max_cost = 1.0` (forward-backward reprojection px), `filter_min_ncc = 0.1`, `filter_min_triangulation_angle = 3.0` deg, `geom_consistency_max_cost = 3.0`, `geom_consistency_regularizer = 0.3`. — [colmap/src/colmap/mvs/patch_match_options.h](https://github.com/colmap/colmap/blob/main/src/colmap/mvs/patch_match_options.h)
- Gipuma (Galliani et al. ICCV 2015): a point is accepted if at least f_con other views are consistent (matching disparity and normal) with the reference view; the paper notes the threshold depends on scene scale. — [Galliani et al. 2015, CVF open access (search excerpt)](https://openaccess.thecvf.com/content_iccv_2015/papers/Galliani_Massively_Parallel_Multiview_ICCV_2015_paper.pdf)
- Fusibile (Gipuma's fusion code) defaults: `depthThresh = 0.5` (disparity units), `normalThresh = 0.52` rad (~30 deg), `numConsistentThresh = 2`, with the comment "how many views need to be consistent? (for update: numConsistentThresh+1)". The kernel tests `fabsf(depth_disp - tmp_depth_disp) < depthThresh`, then `angle < normalThresh`, and keeps the point `if (number_consistent >= numConsistentThresh)`. — [fusibile/algorithmparameters.h](https://github.com/kysucix/fusibile/blob/master/algorithmparameters.h); [fusibile/fusibile.cu](https://github.com/kysucix/fusibile/blob/master/fusibile.cu)
- ACMM fusion (main.cpp): per source view, consistent if `reproj_error < 2.0f && relative_depth_diff < 0.01f && angle < 0.174533f` (10 deg); point kept `if (num_consistent >= 2)`; position averaged over `num_consistent + 1`. — [GhiXu/ACMM main.cpp](https://github.com/GhiXu/ACMM/blob/master/main.cpp)
- ACMH/ACMM-style setting reported elsewhere: disparity threshold 0.3, normal threshold 30, 2 consistent source images "following [Galliani]". — [Xu & Tao 2018, arXiv 1805.07920 (search excerpt)](https://arxiv.org/pdf/1805.07920)
- Original MVSNet (TF) fusion via fusibile: defaults `prob_threshold = 0.8`, `disp_threshold = 0.25`, `num_consistent = 3`, `normal_thresh = 360` (normals effectively ignored). — [YoYo000/MVSNet depthfusion.py](https://github.com/YoYo000/MVSNet/blob/master/mvsnet/depthfusion.py)
- MVSNet_pytorch fusion: per source view consistent if reprojected pixel distance `< 1` and relative depth diff `< 0.01`; keep pixel if `geo_mask_sum >= 3` and photometric mask. Loops over *all* source views listed in pair.txt. — [xy-guo/MVSNet_pytorch eval.py](https://github.com/xy-guo/MVSNet_pytorch/blob/master/eval.py)
- CasMVSNet fusion: same 1 px / 1% test; keep if `geo_mask_sum >= args.thres_view` with default `thres_view = 5`; the line limiting to `num_view` source views is commented out (`# src_views = src_views[:args.num_view]`), so all pair.txt sources vote. Alternative "gipuma" filter defaults: `prob_threshold 0.9`, `disp_threshold 0.25`, `num_consistent 4`. — [alibaba/cascade-stereo CasMVSNet/test.py](https://github.com/alibaba/cascade-stereo/blob/master/CasMVSNet/test.py)
- A fusibile user log shows a run with disparity threshold 0.13, normal threshold 6.283 rad, 3 consistent points that produced no output, illustrating sensitivity to these settings. — [CVP-MVSNet issue #8](https://github.com/JiayuYANG/CVP-MVSNet/issues/8)

### Inferences
- In all these codes the threshold is an absolute count (2, 3, 4 or 5) applied regardless of how many sources are available (DTU pair.txt lists 10 sources). Practitioners tune it per dataset (e.g., CasMVSNet's 5 vs MVSNet's 3) rather than as a fraction of n. Our fixed q = 2 matches this convention; the community norm is not a fraction-of-n quorum.
- Crucially, these are *precision filters for keeping surface points*: raising n with fixed k makes them *more permissive* (more chances to reach k agreements) — the same mechanism that makes our free-space call more permissive. MVS tolerates this because a false surface point is cheap relative to a hole; the asymmetry flips for free-space decisions.
- COLMAP's `min_num_pixels = 5` counts fused pixels across the transitive consistency graph (including the reference), so it is not directly a per-view quorum.

### Gaps
- Exact Gipuma paper default for f_con and its disparity tolerance (paper text not fetched); ACMP and ACMMP fusion code not inspected (assumed similar to ACMM but unverified).
- Tanks and Temples / ETH3D do not prescribe a fusion rule as far as I could find; methods report their own settings. Not verified with a primary source.

## Q3. Volumetric / occupancy approaches (Curless & Levoy, KinectFusion TSDF, OctoMap, evidential grids, space carving)

### Takeaway
Volumetric systems mostly do not use k-of-n quorums at all; they accumulate per-ray evidence additively (weighted TSDF averages, log-odds) with clamping, and many explicitly give occupied evidence priority over free evidence — OctoMap's "occupied nodes have a preference over free ones" within one scan is a direct analogue of our any-hit veto. Evidential (Dempster-Shafer) grids keep "unknown" separate from "free" and represent free-vs-occupied disagreement as an explicit conflict mass, which is the principled version of our veto.

### Cited Findings
- Curless & Levoy 1996 classify every voxel as unseen, empty, or near-surface; all voxels start unseen; space carving marks voxels along lines of sight from the observed surface back to the sensor as empty; hole fillers are extracted at the empty/unseen boundary; a virtual backdrop is used "only for carving space, not for introducing geometry". — [Curless & Levoy, "A Volumetric Method for Building Complex Models from Range Images", section on hole filling](https://graphics.stanford.edu/papers/volrange/paper_2_levels/node6.html); [project page](https://graphics.stanford.edu/papers/volrange/)
- OctoMap defaults: `setOccupancyThres(0.5)` (0 log-odds), `setProbHit(0.7)` (+0.85 log-odds), `setProbMiss(0.4)` (-0.4 log-odds), `setClampingThresMin(0.1192)` (-2 log-odds), `setClampingThresMax(0.971)` (+3.5 log-odds). — [OctoMap AbstractOccupancyOcTree.cpp](https://github.com/OctoMap/octomap/blob/devel/octomap/src/AbstractOccupancyOcTree.cpp)
- OctoMap `insertPointCloud`: "every node in the map is updated only once, and occupied nodes have a preference over free ones" (within a scan, a voxel both traversed by some ray and hit by another is marked occupied). — [OctoMap OccupancyOcTreeBase.h, lines ~82, ~102, ~374](https://github.com/OctoMap/octomap/blob/devel/octomap/include/octomap/OccupancyOcTreeBase.h)
- Note the asymmetry in OctoMap defaults: a hit (+0.85) outweighs roughly two misses (-0.4 each), so one hit vs two misses nets +0.05 (occupied). — derived from [OctoMap defaults](https://github.com/OctoMap/octomap/blob/devel/octomap/src/AbstractOccupancyOcTree.cpp)
- Evidential grids generalise Bayesian occupancy grids with Dempster-Shafer theory over frame {free, occupied}, keeping unknown (mass on the full set) distinct from free. — [Kurdej, Moras, Cherfaoui, Bonnifait, HAL 01056355](https://hal.archives-ouvertes.fr/hal-01056355); [Xiao et al., ISPRS Annals IV-2/W4 2017](https://isprs-annals.copernicus.org/articles/IV-2-W4/171/2017/isprs-annals-IV-2-W4-171-2017.pdf)
- Conflict handling: Dezert, Moras & Pannetier compare Bayesian, Dempster-Shafer, PCR6 and ZPCR6 fusion for lidar grids, noting "disputable behaviors of DS rule have been reported even in low-conflict cases"; conflict masses are analysed explicitly in this literature. — [ONERA C109](https://www.onera.fr/sites/default/files/297/C109.pdf); [Steyer et al. arXiv 1805.10046](https://ar5iv.labs.arxiv.org/html/1805.10046)
- A 2026 paper argues earlier DS-over-Bayesian advantages may stem from unmatched sensor-model parameters rather than the combination rule. — [arXiv 2602.18872 (search excerpt)](https://arxiv.org/pdf/2602.18872)
- Zheng et al. (BMVC 2012) "Efficient and Scalable Depthmap Fusion": each camera votes per voxel — positive "empty" votes in front of the measured surface, decaying votes behind — summed across all views. — [Zheng et al. BMVC 2012](https://www.cs.unc.edu/~ezheng/resources/fusion/bmvc2012.pdf)

### Inferences
- Our any-hit veto is a hard-limit version of OctoMap's "occupied wins over free within a scan" and of the hit > miss weighting asymmetry; it is a known design principle, but OctoMap applies it at voxel resolution within one scan, not as a cross-view veto gated by local depth smoothness.
- The smoothness gate (span < 35 mm) disables the veto exactly where mixed pixels/discontinuities occur — which is also where "behind" votes are most likely to be spurious (a witness ray grazing past a silhouette). So at discontinuities our rule degrades to a pure q-of-n positive vote with no counter-evidence, explaining why more witnesses produce more false "free". Evidential grids would instead register such cases as conflict or unknown rather than free.

### Gaps
- KinectFusion TSDF details (truncation, weight cap, no explicit free-space carving beyond negative-SDF averaging), Kutulakos & Seitz photo hull (conservative carving: a voxel is removed only if photo-inconsistent across its visible views), and visual hull conservativeness are from memory; I did not retrieve primary sources in this session.
- Exact Moras et al. 2011 mass assignments were not retrieved.

## Q4. Learned fusion with free-space constraints; point-cloud fusion rules

### Takeaway
Learned fusion methods encode free-space/occlusion evidence as features rather than as a hard quorum; V-FUSE explicitly borrows Merrell's occlusion and free-space-violation definitions. Point-cloud fusers (Fusibile, COLMAP, MVSNet scripts) are positive-agreement count filters (Q2).

### Cited Findings
- V-FUSE (2023) builds a volumetric representation with long-range visibility constraints, encoding occlusion and free-space-violation evidence (Merrell-style) as sigmoid channels fed to a network. — [V-FUSE, arXiv 2308.08715](https://arxiv.org/html/2308.08715)
- Fusibile point fusion = fixed numConsistentThresh (default 2) on disparity and normal agreement (see Q2). — [fusibile.cu](https://github.com/kysucix/fusibile/blob/master/fusibile.cu)

### Inferences
- The learned-fusion trend replaces hand-set counts with learned weighting of the same visibility cues, implying that count thresholds were found brittle; but I have no direct citation stating that motivation.

### Gaps
- RoutedFusion (Weder et al. CVPR 2020) and NeuralFusion (Weder et al. CVPR 2021) details were not retrieved; from memory they learn TSDF updates / latent fusion and handle outliers implicitly, with no explicit k-of-n rule — unverified.
- ETH3D's own reference fusion settings not found.

## Q5. Statistical analysis of k-of-n voting vs n in depth fusion / visibility

### Takeaway
I found no paper that analyses false-positive rate of a fixed-k-of-n visibility vote as a function of n in depth fusion. Searches surfaced only count-based rules (Merrell, Zheng, MVS filters) and qualitative trade-offs. The effect we observed follows directly from elementary binomial reasoning, which should be presented as our own analysis.

### Cited Findings
- Searches for k-out-of-n visibility / free-space voting false-positive analysis returned Merrell 2007, Zheng et al. 2012, a self-contradiction stereo-confidence paper and robotics costmap papers, none with such an analysis. — [Zheng et al. BMVC 2012](https://www.cs.unc.edu/~ezheng/resources/fusion/bmvc2012.pdf); [Mostegel et al., arXiv 1604.05132](https://arxiv.org/pdf/1604.05132); [Reliability-guided depth fusion costmaps, arXiv 2606.03421](https://arxiv.org/pdf/2606.03421)
- The 2026 costmap paper notes a gate-only rule suppresses false positives but may remove useful edge geometry — a qualitative trade-off, not a view-count analysis. — [arXiv 2606.03421 (search excerpt)](https://arxiv.org/pdf/2606.03421)

### Inferences
- Binomial model (our own, not from literature): if each witness independently gives a spurious "behind by > tau" vote with probability p at a discontinuity, and the veto is disabled there by the smoothness gate, then P(false free) = 1 - (1-p)^n - n p (1-p)^(n-1). For p = 0.1: n = 2 -> 0.010; n = 4 -> 0.052 (about 5x). For p = 0.2: n = 2 -> 0.04; n = 4 -> 0.18. This reproduces the observed n = 2 -> 4 increase and shows it is inherent to fixed-q quorums when no counter-evidence is counted.
- Known fixes in the literature map onto this: (a) signed counting as in Merrell (support minus violations >= 0); (b) fraction-of-n or log-odds accumulation with hit > miss weighting (OctoMap); (c) explicit unknown/conflict states (Curless & Levoy's unseen, evidential grids) instead of forcing "free"; (d) scaling q with n. Only (d) is not found as an established convention in the code surveyed.
- Overall judgement: the components of our rule (count of "behind" witnesses, occupied-wins veto, tolerance bands) are each known designs; the specific combination — fixed q-of-n free vote plus a smoothness-gated any-hit veto on measured RGB-D — was not found as a named published rule, but should be framed as a variant of Merrell-style visibility reasoning rather than as novel.

### Gaps
- No primary source found for a statistical (binomial or otherwise) analysis of fixed-k quorums vs n in visibility-based fusion; independence assumption across witnesses is unrealistic near shared discontinuities and should be flagged if the model is used.
