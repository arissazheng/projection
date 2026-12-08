// Main paper. Build from the repository root:
//   python paper/make_figures.py && python -c "import typst; typst.compile('paper/free-space-voting.typ', output='paper/free-space-voting.pdf')"
#set document(title: "Free-Space Voting at RGB-D Depth Boundaries")
#set page(paper: "us-letter", margin: (x: 0.8in, y: 0.75in), numbering: "1")
#set text(font: "Libertinus Serif", size: 10pt)
#set par(justify: true, leading: 0.55em, spacing: 0.9em)
#set heading(numbering: "1.")
#show heading.where(level: 1): set text(size: 12pt)
#show heading.where(level: 2): set text(size: 10.5pt)
#show figure.caption: set text(size: 9pt)
#show table: set text(size: 9pt)
#set table(stroke: none, inset: (x: 5pt, y: 2.6pt))
#let rule = table.hline(stroke: 0.6pt)

#align(center)[
  #text(size: 16pt, weight: "bold")[Free-Space Voting at RGB-D Depth Boundaries] \
  #text(size: 11.5pt)[An Audit of View Budgets, Vote Thresholds and Veto Gates] \
  #v(2pt)
  #text(size: 10pt)[Arissa Zheng, Andy Wang, Cheryl Wang, Jimmy Liu]
]

#block(inset: (x: 0.35in))[
  #set text(size: 9.5pt)
  *Abstract.* When a user drags a tray in an editor for a reconstructed room, the mug resting on it should move too. One way to check whether the mug really rests on the tray is to ask the depth cameras whether the contact point is empty. We audit a rule that calls a point empty when at least a minimum number of views see past it, and lets any clean surface observation veto the call. On three TUM recordings and two GraspNet scenes, going from two to four views while still requiring two votes raised boundary disagreement with the reference depth by 5.73 percentage points (paired anchor interval 4.68–7.00) and offset detection by 15.29 points; interior disagreement fell by 0.40 points. Reference returns far from both local depth extremes, likely mixed pixels, supply 60% of newly free calls, but the increase persists without them. The cause is partly the veto gate: a smoothness check meant for free votes also discards witnesses that do see the surface. Letting any return in the witness's 3 × 3 lookup veto cuts the TUM increase from +5.39 to +0.64 points (−0.23 to +1.64) and raises detection at matched disagreement for most rules. Measured-depth and fitted-mesh references in HILO give different signs. All findings concern agreement with specified references, not physical error at 15 mm.
]

= Introduction
In a gesture-driven editor for reconstructed rooms, moving an object should also move what rests on it. The editor stores this as a _support relation_ (the mug is held up by the tray) and can veto a proposed relation if the depth cameras show empty space at the contact. More depth views can resolve an occluded contact. But each added view can also create a new "empty" decision by supplying a needed vote, or cancel one by seeing the surface. These effects compete. Around depth discontinuities, a small projection shift can land a query on a different surface, and the reference return itself may be wrong. A larger view count is therefore not a confidence measure unless the decision rule and the reference are specified.

Volumetric fusion and occupancy maps already separate observed free space from unknown space [1, 2], and depth-map fusion weighs competing visibility observations [3, 4]. Multiview stereo pipelines such as COLMAP keep a depth only if enough views agree with it [9]. We study a related query-level interaction: a minimum free-vote count combined with an any-hit veto, where the same views can either support or cancel a free decision. We vary the vote count, cutoff, veto gate and reference on matched RGB-D probes and test every starting pair within the chosen four views. The audit yields one concrete design change: letting a witness veto whenever any pixel of its lookup sees the queried surface. Depth uncertainty and mixed returns near discontinuities [10] motivate the reference controls. We do not propose a new mapping algorithm.

= Paired protocol
Let $r_i$ be measured depth minus query depth along witness camera $i$'s optical axis, and let $c_i$ indicate a valid, locally smooth witness reading. A positive residual means the measured return lies behind the query. For a view set $V$, quorum $q$ and free cutoff $tau$, the rule is
$ "free"(V, q, tau) = [ sum_(i in V) [c_i and r_i > tau] >= q ] and not [exists i in V : c_i and |r_i| <= 15 "mm"]. $
Brackets denote indicators. A clean return more than 15 mm in front of the query is an occlusion: neither a free vote nor a hit. Missing or spatially mixed depth does not vote. Because the veto is fixed at 15 mm, cutoffs at or below 15 mm are equivalent. At that operating point, expanding 2-of-2 to 2-of-4 cannot remove an existing free vote; a cancellation requires a newly added clean hit. We report the net change as the fraction promoted minus the fraction cancelled, over a shared denominator.

#figure(
  table(columns: (auto, 1fr), align: (left, left),
    rule,
    [*Component*], [*Protocol*], table.hline(stroke: 0.4pt),
    [Reference probes], [Backproject an 8-pixel grid. All nine reference depths on a 3 × 3 stencil spaced two pixels apart must be 0.45–3 m. A span of at least 35 mm marks a boundary.],
    [Witness lookup], [Nearest projected pixel; the native 3 × 3 neighborhood must be valid with depth span below 35 mm.],
    [Probe labels], [Surface at measured reference depth; offsets of 20, 30, 40 and 60 mm in front along the optical axis. Every probe stays in its denominator.],
    [View sets], [Four candidate scoring views; compare their first pair and all six pairs. Extra agreement-check views never score.],
    [Aggregation], [Pool probes within a sensor condition, average sensor directions within each GraspNet scene, then weight the five captures equally.],
    rule,
  ),
  caption: [Common geometry and scoring protocol.],
) <tab:protocol>

*Cameras and eligibility.* For TUM RGB-D [5], we associate the nearest motion-capture pose within 20 ms, without interpolation. Candidate frames lie 0.10–3 s from the reference, with camera centers 3.5–28 cm away and optical-axis dot product at least 0.9. We select by increasing time difference, with at least 3.5 cm between selected centers. The first four of six views score and the last two serve the reference cross-check. One of 64 Freiburg 2 desk anchors lacked six views. For GraspNet-1Billion [6], two static scenes use Kinect reference and RealSense witnesses, and vice versa. Candidates are sorted by camera-center distance (3.5–65 cm, axis dot product ≥ 0.5); we take the first quartet with 3.5 cm pair separation, and two held-out check views from the anchor's own sensor. The nearest opposite-sensor view screens tabletop alignment, independently of scoring: at least 100 reference samples within 18 mm of table height, at least 40% agreeing within 30 mm, and median clean absolute residual at most 15 mm. All 32 anchors passed. This screen does not certify edge alignment.

*Endpoints.* _Surface reference disagreement_ is the fraction of reference surface probes classified as free. _Offset detection_ is the same decision rate on front-of-surface probes. A disagreement can reflect a bad reference return, a witness lookup onto another surface, calibration or pose error, or a combination. Offset probes are defined relative to the same reference, so they are not metrology-verified empty space. Both rates include undecided cases.

= Promotions dominate the boundary change
#figure(
  image("fig_transitions.svg", width: 100%),
  caption: [*Vote-and-veto transitions.* A: newly free and cancelled calls after expanding the first pair, as percentages of all surface probes in each region (equal-capture average). B: boundary disagreement for the first pair, the range over all six two-view subsets, and the four-view rule with the frozen clean-hit veto and with the relaxed any-center-hit veto (§3.2). The range shows sensitivity to view choice, not sampling uncertainty.],
) <fig:transitions>

At the common 15 mm point, expanding the first pair created new free calls on 7.05% of boundary surface probes and cancelled calls on 1.32%, a net increase of 5.73 pp. In interiors, promotions occurred on 0.85% and cancellations on 1.25%, a net decrease of 0.40 pp. The difference in promotion rates drives the opposite changes. These counts explain the classifier's transitions without identifying which physical observation is correct. After averaging sensor directions, the four-view boundary disagreement and detection exceed every two-view pair in every capture. In the GraspNet 0017 RealSense-reference direction alone, four views tie the highest pair at 13 of 78 surface probes. The all-pair result applies to the selected four cameras, not to arbitrary camera placement.

== Which boundary probes are promoted?
We label a boundary probe _foreground-side_ if its reference depth is within 15 mm of the stencil minimum, _background-side_ if within 15 mm of the maximum, and _ambiguous_ otherwise. Because a boundary span is at least 35 mm, an ambiguous depth is more than 15 mm from both extremes: a mixed return or a genuinely intermediate surface. Ambiguous probes are 52% of pooled boundary sites (53,439 of 102,451) and supply 60% of promotions (4,541 of 7,511). With equal capture weights the net change is +9.43 pp on ambiguous probes and +4.61 pp on the rest, against +5.73 pp overall (pooled: +6.52, +3.92 and +5.28 pp). Foreground-side sites are promoted more often than background-side sites (8.81% vs. 3.01% pooled) in all seven sensor conditions at the 15 mm band, and in the three TUM captures at 10 and 20 mm bands as well.

The first pair starts with exactly one free vote and no hit on 15.70% of boundary probes versus 2.57% of interior probes; 42.53% and 35.13% of these later promote. An exact symmetric decomposition attributes 5.10 pp of the 6.37 pp pooled promotion gap to the different share of one-vote starts, 0.68 pp to different one-vote conversion, and 0.60 pp to zero-vote starts. One-vote starts are common at boundaries because many lookups cast no vote: 21–23% of first-pair boundary lookups fail the smoothness gate, versus 2.2% in interiors.

= Vote thresholds and operating points
#figure(
  image("fig_tradeoff.svg", width: 100%),
  caption: [Boundary operating points for free cutoffs from 5 (A) or 15 (B) to 60 mm, with a 15 mm surface-hit veto. Large markers show 15 mm; cutoffs of 5–15 mm coincide. A: frozen rule on all five captures; the outlined square is the descriptive 40 mm comparison. B: frozen veto (dotted, filled markers) versus the neighborhood veto of §5 (solid, open markers) on the three TUM captures.],
) <fig:tradeoff>

#figure(
  table(columns: (auto, 1fr, 1fr, 1fr), align: (left, right, right, right),
    rule,
    [*Rule*], [*Cutoff (mm)*], [*Disagreement (%)*], [*Detection (%)*], table.hline(stroke: 0.4pt),
    [2 of 2], [15], [7.03], [28.69],
    [2 of 4], [15], [12.76], [43.98],
    [2 of 4], [40], [6.83], [28.41],
    [3 of 4], [15], [6.67], [30.28],
    [4 of 4], [15], [3.16], [17.29],
    rule,
  ),
  caption: [Descriptive operating points on the five evaluation captures.],
) <tab:ops>

The operating curves overlap, and no rule dominates over all observed points: changing the vote count or cutoff mostly moves the decision along a shared trade-off. On the evaluation captures, 2-of-4 at 40 mm nearly matches 2-of-2 at 15 mm on both endpoints. To check whether that match can be chosen without looking at evaluation data, we picked the closest disagreement match on Freiburg 1 desk over 15–60 mm. The development target was 5.92%; the closest candidate, 60 mm, reached only 7.08%. On evaluation it gave 3.28% disagreement and 16.06% detection, both below baseline. The same rule and cutoff gave 2.70%, 6.71% and 3.89% on the three TUM evaluation recordings, so a single development recording cannot calibrate this operating point. The operating point depends on the recording, not only on the rule.

Relative to 2-of-2 at 15 mm, 2-of-4 changed disagreement by +5.73 pp (4.68 to 7.00) and detection by +15.29 pp (13.57 to 17.58). For 3-of-4 the changes were −0.36 pp (−1.36 to +0.51) and +1.59 pp (+0.24 to +3.24). Intervals are paired 95% anchor resamples conditional on these captures, not uncertainty across new scenes. The 3-of-4 detection gain comes from GraspNet: on TUM alone, the changes were −0.97 pp disagreement and +0.08 pp detection. In each GraspNet scene, 3-of-4 raised the disagreement count by exactly one probe with RealSense as reference and left it unchanged with Kinect, which cannot establish a sensor-specific effect. Per-recording changes on TUM were −1.71, −0.67 and −0.52 pp (32,430, 30,083 and 39,380 boundary surface probes).


= Letting nearby returns veto
The frozen rule needs a smooth 3 × 3 neighborhood both to vote free and to veto. At an edge, a witness can return the queried surface yet be disqualified by the depth jump beside it. In the supplement's background-side example, a −7.5 mm return cannot veto because its neighborhood spans 36.6 mm. We kept free votes unchanged and relaxed only the veto, in two steps. The _center veto_ lets any valid center return within ±15 mm cancel. The _neighborhood veto_ lets any valid return in the 3 × 3 lookup cancel if it lies within ±15 mm of the query depth. Neither changes which readings vote free.

The center veto lowered the fixed-quorum boundary increase from +5.73 to +4.59 pp over the five captures (veto effect −1.14 pp, interval −1.25 to −1.03) and from +5.39 to +3.48 pp on TUM. An independent reimplementation reproduced the TUM value exactly. On the three TUM captures, the neighborhood veto lowered the increase to +0.64 pp (−0.23 to +1.64), while detection still rose by 7.24 pp (5.91 to 8.65). Neighborhood 2-of-4 also beat the frozen two-view baseline on both boundary endpoints: −1.71 pp disagreement (−2.67 to −0.61) and +2.08 pp detection (+0.58 to +3.63). In interiors it was more conservative, with disagreement −1.85 pp and detection −7.82 pp. A different operating point is not by itself an improvement, so we compared each neighborhood-veto rule with the best frozen-veto detection at no higher disagreement, over all four vote rules and seven cutoffs (Figure 2B). The neighborhood veto gained 1.6–6.9 pp at boundaries and 7.9–10.6 pp in interiors for the three- and four-view rules. It tied 2-of-2 at boundaries (−0.1 pp). On Freiburg 1 desk, the development recording, all eight rule–region pairs gained 1.8–10.4 pp. We designed this variant after inspecting the evaluation results, and did not rerun it on GraspNet or HILO. It still needs confirmation on new captures, and a neighborhood return near the query depth can belong to an adjacent surface.

= Reference choice and boundary definition
Two held-out clean views must agree within 10 mm of a surface probe for it to pass the reference cross-check. Only 2.2–10.6% of boundary surface probes pass. On TUM, where 669–2,458 probes per recording pass, the fixed-quorum increase vanishes (−0.09 pp; range −0.52 to +0.45). GraspNet retains only 4–19 probes per direction and is not interpretable here. Selection alone changes the result, and it cannot resolve the discarded cases.

HILO [7] supplies separately scanned object meshes with fitted poses. At one elevation we use three anchor arcs per scene (2, 4, 6), pairing ±45° witnesses and adding ±90° witnesses; all HILO results rest on these three arcs. On the original mesh-only population, 2-of-4 minus 2-of-2 changes by −3.4, +0.2 and +7.0 pp, and four views fall inside the range of six pairs in two scenes. The matched comparison below also requires valid measured center and stencil depths, which removes some mesh-defined sites; this explains the two different near-zero estimates for scene 13. We pool sites across arcs within each scene.

On shared pixels we compare measured and fitted-mesh backprojection under each of two edge masks. All six measured-depth changes are positive (+2.44 to +25.00 pp), while the mesh-depth changes are mixed. On mesh-defined edges, scene 00 changes from negative to positive, scene 13 is near zero with mesh depth, and scene 48 decreases but stays positive with measured depth. HILO's wider view spacing may contribute to its larger changes, but comparing across datasets cannot isolate spacing. Swapping the depth moves the 3D query and its projected witness pixels, even with the witness cameras fixed.

#figure(
  table(columns: (auto, auto, 1fr, 1fr, 1fr), align: (left, left, right, right, right),
    rule,
    [*Scene*], [*Edge mask*], [*Shared sites*], [*Mesh depth (pp)*], [*Sensor depth (pp)*], table.hline(stroke: 0.4pt),
    [00], [Mesh], [1,601], [−3.50], [+2.44],
    [00], [Sensor], [377], [−4.77], [+21.49],
    [13], [Mesh], [1,591], [−0.19], [+10.25],
    [13], [Sensor], [1,021], [+1.18], [+22.43],
    [48], [Mesh], [1,973], [+6.23], [+3.85],
    [48], [Sensor], [812], [+5.30], [+25.00],
    rule,
  ),
  caption: [Same-camera HILO comparison: 2-of-4 minus 2-of-2 in reference disagreement. Both depth variants in a row use the same anchor pixels and witness cameras.],
) <tab:hilo>

On sensor-defined edges, the absolute sensor–mesh depth gap has a median of 23.83, 24.00 and 48.37 mm in the three scenes. Restricting to gaps of at most 15 mm keeps 109/377, 329/1,021 and 115/812 sites, and the measured-depth increases shrink from +21.49, +22.43 and +25.00 pp to +3.67, +2.43 and +7.83 pp. Agreement selects a smaller population and cannot certify either depth as physical truth.

= Limits and conclusion
Nearby TUM anchors can share witness frames, and the two GraspNet directions share scenes. The paired anchor bootstrap resamples within each condition and keeps all policies paired; it measures sensitivity to anchor sampling on these captures, not performance in new rooms. Later TUM witnesses are farther from the anchor in time by construction, and the fixed depth tolerance does not model noise growth with range. Even smooth interiors show 2.6% two-view disagreement, a floor whose plausible sources, such as unsynchronized poses and depth quantization, we did not isolate. In a separately surveyed Bonn scene [8], projected scanner depths differed from RGB-D by a median of 32 mm on interiors, too coarse to judge individual 15 mm edge calls.

For practitioners: when changing the number of views, scale the vote count and compare both endpoints at cutoffs frozen on development data, and expect those cutoffs to shift between recordings. Report ambiguous-depth probes separately, and show which initial vote states create the opportunity to flip. Do not let a smoothness gate written for free votes discard veto evidence: on our TUM captures, a lookup-neighborhood veto removed most of the fixed-quorum boundary increase and improved the trade-off. Report boundary results by reference construction, and disclose how many sites survive any agreement filter. None of this replaces an independently calibrated physical reference or an evaluation of the editor with users.

#heading(numbering: none)[References]
#set text(size: 8.8pt)
#set par(spacing: 0.6em)
[1] B. Curless and M. Levoy. A volumetric method for building complex models from range images. SIGGRAPH, 1996. \
[2] A. Hornung et al. OctoMap: An efficient probabilistic 3D mapping framework based on octrees. Autonomous Robots 34, 2013. \
[3] P. Merrell et al. Real-time visibility-based fusion of depth maps. ICCV, 2007. \
[4] N. Burgdorfer et al. V-FUSE: Volumetric depth map fusion with long-range constraints. ICCV, 2023. \
[5] J. Sturm et al. A benchmark for the evaluation of RGB-D SLAM systems. IROS, 2012. \
[6] H.-S. Fang et al. GraspNet-1Billion: A large-scale benchmark for general object grasping. CVPR, 2020. \
[7] X. Song, M. Li, S. Banerjee, and N. K. Banerjee. Dataset of RGB-D images of object collections from multiple viewpoints with aligned high-resolution 3D models of objects. Data in Brief 65:112450, 2026. \
[8] E. Palazzolo et al. ReFusion: 3D reconstruction in dynamic environments for RGB-D cameras exploiting residuals. IROS, 2019. \
[9] J. L. Schönberger, E. Zheng, M. Pollefeys, and J.-M. Frahm. Pixelwise view selection for unstructured multi-view stereo. ECCV, 2016. \
[10] K. Khoshelham and S. O. Elberink. Accuracy and resolution of Kinect depth data for indoor mapping applications. Sensors 12(2), 2012.
