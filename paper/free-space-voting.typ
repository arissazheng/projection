// Main paper. Build from the repository root:
//   python paper/make_figures.py && python -c "import typst; typst.compile('paper/free-space-voting.typ', output='paper/free-space-voting.pdf')"
#set document(title: "When More Views Hurt: The Free-Space Check Behind a Gesture-Driven Room Editor")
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
  #text(size: 16pt, weight: "bold")[When More Views Hurt] \
  #text(size: 11.5pt)[The Free-Space Check Behind a Gesture-Driven Room Editor] \
  #v(2pt)
  #text(size: 10pt)[Arissa Zheng, Andy Wang, Cheryl Wang, Jimmy Liu]
]

#block(inset: (x: 0.35in))[
  #set text(size: 9.5pt)
  *Abstract.* Room Explorer turns a phone video into a photoreal Gaussian-splat room that can be projected on a wall, walked through with bare-hand webcam gestures, and edited by moving segmented objects. An editor like this must decide what rests on what, so that a mug follows the tray it sits on. One natural test asks several depth views whether the contact is empty. We audit such a test on public RGB-D data: a point is free if at least two views see past it and no view sees its surface. We expected more views to make the test safer. At object edges they made it worse: going from two to four views raised disagreement with the reference depth by 5.73 percentage points over five captures. We trace this to an asymmetry. A smoothness gate written for "behind" votes also silenced the views that saw the surface, so extra views added votes but not vetoes. On three TUM evaluation recordings, letting any pixel of the 3 × 3 lookup veto removes the growth through six views (+0.64 pp at four, −0.72 pp at six), while scaling the vote count or using a signed vote count does not. Findings concern agreement with sensor references, not physical truth.
]

#figure(
  grid(columns: 2, gutter: 4pt,
    image("fig_room.jpg", width: 100%), image("fig_segmented.jpg", width: 100%)),
  caption: [*Room Explorer.* Left: a kitchen reconstructed from one phone video, in the browser viewer used for projection. Right: a second room after text-prompted segmentation into 19 movable objects; the ring marks the selected mug, which the user drags across the counter.],
) <fig:system>

= Introduction
We set out to build a room you can rearrange with your hands. Room Explorer (§3) reconstructs a room from a phone video, shows it full-screen on a projector, and lets a person standing in front of a webcam look around and walk forward with hand poses. Objects are segmented and can be dragged. The next step, carrying what rests on a moved object, needs a _support relation_ (the mug is held up by the tray) and a way to reject wrong ones. A standard check is free-space evidence: if depth cameras see empty space at the supposed contact, the relation is vetoed.

Phone-video splats have no metric depth, so we studied that check on RGB-D benchmarks with measured depth (TUM RGB-D [5], GraspNet-1Billion [6], HILO [7]). Our working assumption was that more views give a safer answer. That assumption failed, and explaining why became the project's main finding. Under a fixed vote count, extra views at object edges add free calls faster than they cancel them. Part of the cause is our own design: a reliability gate written for the votes also removed the views that could veto. The fix is old, a neighborhood depth test like percentage-closer filtering [13], applied to the veto side only.

*Contributions.* (1) A working browser system that combines phone-video splat capture, text-prompted 3D object segmentation, webcam hand-gesture navigation for projected display, and object moves with an optional support graph. (2) An audit showing that a fixed-quorum free-space rule with a smoothness-gated veto produces more false free calls at depth edges as views are added, with a mechanism that a simple binomial model reproduces. (3) A comparison of fixes on up to six views: an ungated neighborhood veto stops the growth on our TUM evaluation recordings, while scaled or signed vote counts do not.

= Related work
*What already exists.* Free-space reasoning over depth maps is long established. Curless and Levoy separate unseen from empty space [1]. Merrell et al. score a depth hypothesis by the views that occlude it minus its free-space violations [3], and V-FUSE feeds the same cues to a learned fuser [4]. MVS fusion keeps a point when a fixed number of views agree: two in COLMAP [9], Gipuma [11] and ACMM [12], three in PMVS [14]. Occupancy maps weight hits above misses [2]. In detection theory, the false-alarm rate of a fixed k-of-n rule grows with n [15]. Neighborhood depth tests with tolerance are standard in shadow mapping [13], and depth-edge returns are often discarded as mixed or flying pixels [10, 16]. Support relations have been inferred from RGB-D since Silberman et al. [17], including from fused multi-view data [18]. Recent scan and radiance-field editors keep supported objects attached through "on top of" hierarchies [19, 20]. Gaussian-splat editors segment and move objects [21, 22]. Open-source projects already walk through splat houses with MediaPipe hand gestures [24] and rearrange segmented splat rooms from text [25].

*How we differ.* Each part of Room Explorer exists somewhere; we combine bare-webcam gesture navigation of a projected, phone-captured room with object-level segmentation and support-aware moves. None of the editors above verifies a support edge with multi-view depth evidence. On the audit side, we found no prior report that a reliability gate applied to vetoes but not to votes makes a fixed quorum worse as views are added. Our search covered papers, code and project pages, but we read Merrell et al. [3] and most recent arXiv work only in abstract form and did not inspect the edge handling of KinectFusion-style systems, so this absence is tentative.

= Room Explorer

*Capture and reconstruction.* The user records one video, or 12–500 overlapping photos. COLMAP structure-from-motion [26] registers the frames and a Gaussian-splat model [23] is trained with gsplat for 7,000 steps by default (Brush on Apple silicon). The result is a portable `.ply` with a starting camera, rendered in the browser by the PlayCanvas SuperSplat viewer.

*Segmentation.* SAM 3 [27] segments and tracks text-prompted objects (26 household categories) across the aligned frames in overlapping 40-frame windows. Each splat then votes for an object label in every frame where its center is the rendered visible surface (within 5% depth). A splat joins an object if at least three frames and at least half of its visible frames agree. This is itself a k-of-n visibility vote, one reason we audited one.

*Gestures and projection.* MediaPipe's hand landmarker [28] runs in the browser on a 640 × 480 webcam stream at 20 Hz. A finger counts as extended if its tip is 1.15 times farther from the wrist than its middle joint. An open palm steers the view: palm displacement maps to yaw and pitch. An index finger alone walks forward at constant speed; any other pose stops. A pose must hold for three frames before it acts. A full-screen mode keeps the camera inset visible, so the room can be projected on a wall and driven from across the room.

*Objects and support.* The user picks an object and drags it on a horizontal plane through its center. If a room provides a support graph, children with a confirmed contact edge move with their parent, and uncertain edges are shown for review so the user can leave a child behind. An offline tool patches the hole a moved object leaves on a flat surface. The shared rooms do not yet include support graphs: phone splats lack the metric depth that the free-space check needs, which is why the rest of this paper studies that check on RGB-D data.

= The free-space check
Let $r_i$ be measured depth minus query depth along witness camera $i$'s optical axis, and let $c_i$ indicate a valid witness lookup whose native 3 × 3 neighborhood spans less than 35 mm. For a view set $V$, quorum $q$ and cutoff $tau$ (15 mm unless noted),
$ "free"(V, q, tau) = [ sum_(i in V) [c_i and r_i > tau] >= q ] and not [exists i in V : c_i and |r_i| <= 15 "mm"]. $
A positive residual means the witness sees past the query. Missing or mixed depth does not vote, and in the original rule it cannot veto either. We backproject an 8-pixel grid of reference pixels and call a probe _boundary_ when its 3 × 3 reference stencil (2-pixel spacing) spans at least 35 mm. _Disagreement_ is the fraction of probes placed at the measured reference surface that are called free. _Detection_ is the free rate on probes 20–60 mm in front of it. Both are defined against the sensor reference, so they measure agreement, not physical error. Witnesses are nearby frames selected by time and pose only (Appendix A). We report three TUM evaluation recordings and two GraspNet scenes weighted equally, with paired 95% intervals from resampling anchors within each recording. Freiburg 1 desk was used for development.

= Results
== More views, more false free calls at edges
#figure(
  image("fig_transitions.svg", width: 100%),
  caption: [*Vote-and-veto transitions.* A: newly free and cancelled calls after expanding the first pair to four views, as percentages of surface probes (equal-capture average). B: boundary disagreement for the first pair, the range over all six two-view subsets, and the four-view rule with the original veto and with any-center-hit veto. The range shows sensitivity to view choice, not sampling uncertainty.],
) <fig:transitions>

Going from 2-of-2 to 2-of-4 raised boundary disagreement by +5.73 pp (4.68 to 7.00) and detection by +15.29 pp; in smooth interiors disagreement fell by 0.40 pp. New free calls occurred on 7.05% of boundary surface probes and cancellations on 1.32% (interiors: 0.85% and 1.25%). Four views exceed every two-view subset in every capture after averaging GraspNet's sensor directions. The promotions come from probes that start with exactly one free vote and no hit: 15.70% of boundary probes versus 2.57% in interiors. These are common at edges because 21–23% of boundary lookups fail the smoothness gate, against 2.2% in interiors. Probes whose reference depth lies far from both local extremes, likely mixed pixels, are 52% of boundary sites and supply 60% of promotions, but the increase persists without them (+4.61 pp).

== Why: votes accumulate, gated vetoes do not
#figure(
  image("fig_views.svg", width: 100%),
  caption: [*Adding up to six views on the three TUM evaluation recordings.* A: boundary disagreement with the quorum fixed at two. Dashed: an independent-witness model using each policy's per-witness vote and veto rates. Dotted: the development recording. B: boundary operating points as $n$ grows from 2 to 6 (large marker: $n = 6$) for fixed, majority ($q = ceil(n slash 2)$) and unanimous quorums, and for a signed count without a hard veto.],
) <fig:views>

The selector provides six witnesses per anchor, so we extended the TUM audit from four to six views. With the original rule, disagreement rose from 6.93% at $n = 2$ to 12.31% at $n = 4$ and stayed there (12.26% at $n = 6$; +5.33 pp, 4.20 to 6.53). A model that treats witnesses as independent explains the shape. If each witness vetoes with probability $h$ and otherwise votes free with probability $v$, then $P("free") = (1-h)^n P("Bin"(n, v) >= 2)$. The binomial tail grows with $n$, and the veto term shrinks it only as fast as $h$ allows. The gate lowers $h$ at edges, so votes win. With measured rates the model predicts a rise of +5.09 pp from two to four views against +5.39 pp observed. It underestimates the level by about 2.6 pp, as expected when witnesses share edges and errors. Letting any valid center return veto helps partially (+2.39 pp at six views). Letting any return in the 3 × 3 lookup within ±15 mm veto turns the curve over: +0.64 pp at four views (−0.23 to +1.64) and −0.72 pp at six (−1.49 to +0.13), while detection still rises by 5.00 pp (3.42 to 6.60). The 3 × 3 window is not a tuned peak: every window from 3 × 3 to 7 × 7 stopped the growth at every tolerance from 10 to 25 mm (one exception: 3 × 3 at 10 mm, +1.81 pp at four views), while a 1 × 1 window needed 25 mm (Appendix D).

== Comparing fixes
Scaling the quorum does not fix the original rule. A majority quorum with the gated veto still disagrees more at six views (8.15%) than 2-of-2 (6.93%); unanimity is safe but gives up most detection (1.07% disagreement, 13.01% detection at $n = 6$). A Merrell-style signed count [3], free if votes minus surface hits is at least one, is the worst at edges: 20.71% disagreement at two views and 27.24% at six. A hard veto matters at edges because one witness seeing the surface should outweigh several that see past it. To compare policies at matched risk, we took each neighborhood-veto policy and found the best detection of any original-veto policy (all quorums, budgets two to six, and cutoffs 15–60 mm) at no higher disagreement. With six views, the neighborhood veto with $q = 2$ gained 8.2 pp of boundary detection and 9.3 pp in interiors; with a majority quorum it gained 10.2 and 16.3 pp. It does not help at two views (−0.1 pp at boundaries).

The fix is not uniform. On the development recording, Freiburg 1 desk, the neighborhood veto cut the four-view increase from +8.91 to +3.76 pp but did not remove it (Figure 3A, dotted). We designed the variant after seeing evaluation results and have not run it on GraspNet or HILO. A neighborhood return near the query depth can also belong to an adjacent surface, which errs toward "not free".

= Limits and conclusion
The references are sensors, not ground truth. Only 2.2–10.6% of boundary probes pass a two-view reference cross-check, and on those TUM probes the fixed-quorum increase vanishes (−0.09 pp). On HILO, measured-depth and fitted-mesh references give opposite signs in some scenes (Appendix C). Nearby anchors share frames, later TUM witnesses are farther in time by construction, and our intervals cover anchor sampling on these recordings, not new rooms. We have not evaluated gesture accuracy or support decisions inside Room Explorer rooms.

What changed along the way: we began by asking whether more cameras make a support veto safer, found that they did not at edges, and traced the cause to our own gate. For practitioners: when adding views, either scale the quorum or check that the veto sees at least as much evidence as the votes; never let a reliability filter for votes silence vetoes; and report boundary and interior results separately.

#heading(numbering: none)[References]
#set text(size: 8.6pt)
#set par(spacing: 0.55em)
[1] B. Curless and M. Levoy. A volumetric method for building complex models from range images. SIGGRAPH, 1996. \
[2] A. Hornung et al. OctoMap: An efficient probabilistic 3D mapping framework based on octrees. Autonomous Robots 34, 2013. \
[3] P. Merrell et al. Real-time visibility-based fusion of depth maps. ICCV, 2007. \
[4] N. Burgdorfer et al. V-FUSE: Volumetric depth map fusion with long-range constraints. ICCV, 2023. \
[5] J. Sturm et al. A benchmark for the evaluation of RGB-D SLAM systems. IROS, 2012. \
[6] H.-S. Fang et al. GraspNet-1Billion: A large-scale benchmark for general object grasping. CVPR, 2020. \
[7] X. Song, M. Li, S. Banerjee, and N. K. Banerjee. Dataset of RGB-D images of object collections from multiple viewpoints with aligned high-resolution 3D models of objects. Data in Brief 65:112450, 2026. \
[8] E. Palazzolo et al. ReFusion: 3D reconstruction in dynamic environments for RGB-D cameras exploiting residuals. IROS, 2019. \
[9] J. L. Schönberger, E. Zheng, M. Pollefeys, and J.-M. Frahm. Pixelwise view selection for unstructured multi-view stereo. ECCV, 2016. \
[10] K. Khoshelham and S. O. Elberink. Accuracy and resolution of Kinect depth data for indoor mapping applications. Sensors 12(2), 2012. \
[11] S. Galliani, K. Lasinger, and K. Schindler. Massively parallel multiview stereopsis by surface normal diffusion. ICCV, 2015. \
[12] Q. Xu and W. Tao. Multi-scale geometric consistency guided multi-view stereo. CVPR, 2019. \
[13] W. T. Reeves, D. H. Salesin, and R. L. Cook. Rendering antialiased shadows with depth maps. SIGGRAPH, 1987. \
[14] Y. Furukawa and J. Ponce. Accurate, dense, and robust multiview stereopsis. TPAMI 32(8), 2010. \
[15] P. K. Varshney. Distributed Detection and Data Fusion. Springer, 1997. \
[16] M. Sabov and J. Krüger. Identification and correction of flying pixels in range camera data. SCCG, 2008. \
[17] N. Silberman, D. Hoiem, P. Kohli, and R. Fergus. Indoor segmentation and support inference from RGBD images. ECCV, 2012. \
[18] Z. Zhang, Z. Ge, and J. Renz. Support relation analysis from multi-view RGB-D. arXiv:1905.04084, 2019. \
[19] M. E. Boudjoghra et al. ScanEdit: Hierarchically-guided functional 3D scan editing. ICCV, 2025. \
[20] Structured-NeRF: Hierarchical scene graph with neural representation. ECCV, 2024. \
[21] M. Ye et al. Gaussian Grouping: Segment and edit anything in 3D scenes. ECCV, 2024. \
[22] J. Cen et al. Segment any 3D Gaussians. arXiv:2312.00860, 2023. \
[23] B. Kerbl, G. Kopanas, T. Leimkühler, and G. Drettakis. 3D Gaussian splatting for real-time radiance field rendering. ACM TOG 42(4), 2023. \
[24] bellevue-home-materialize: webcam hand-gesture walkthrough of a Gaussian-splat house. github.com/paolotosolini/bellevue-home-materialize, 2026. \
[25] gaussian-splats-to-3d-scenes: segment and rearrange splat rooms from text. github.com/Soorya2201/gaussian-splats-to-3d-scenes, 2026. \
[26] J. L. Schönberger and J.-M. Frahm. Structure-from-motion revisited. CVPR, 2016. \
[27] N. Carion et al. SAM 3: Segment anything with concepts. arXiv, 2025. \
[28] F. Zhang et al. MediaPipe Hands: On-device real-time hand tracking. arXiv:2006.10214, 2020.

#pagebreak()
#set text(size: 9.5pt)
#set par(spacing: 0.8em)
#heading(numbering: none)[Appendix A. Protocol details]

#figure(
  table(columns: (auto, 1fr), align: (left, left),
    rule,
    [*Component*], [*Protocol*], table.hline(stroke: 0.4pt),
    [Reference probes], [Backproject an 8-pixel grid. All nine reference depths on a 3 × 3 stencil spaced two pixels apart must be 0.45–3 m. A span of at least 35 mm marks a boundary.],
    [Witness lookup], [Nearest projected pixel; the native 3 × 3 neighborhood must be valid with depth span below 35 mm.],
    [Probe labels], [Surface at measured reference depth; offsets of 20, 30, 40 and 60 mm in front along the optical axis. Every probe stays in its denominator.],
    [View sets], [TUM: six selected witnesses in order of time offset; budgets use the first $n$. Five-capture results use the first four and compare their first pair and all six pairs.],
    [Aggregation], [Pool probes within a sensor condition, average sensor directions within each GraspNet scene, then weight captures equally.],
    rule,
  ),
  caption: [Common geometry and scoring protocol.],
) <tab:protocol>

*Cameras and eligibility.* For TUM RGB-D we associate the nearest motion-capture pose within 20 ms, without interpolation. Candidate frames lie 0.10–3 s from the reference, with camera centers 3.5–28 cm away and optical-axis dot product at least 0.9. We select by increasing time difference, with at least 3.5 cm between selected centers, and require six views (one of 64 Freiburg 2 desk anchors lacked them). For GraspNet-1Billion, two static scenes use Kinect reference and RealSense witnesses, and vice versa. Candidates are sorted by camera-center distance (3.5–65 cm, axis dot product ≥ 0.5); we take the first quartet with 3.5 cm pair separation, and two held-out check views from the anchor's own sensor. The nearest opposite-sensor view screens tabletop alignment, independently of scoring: at least 100 reference samples within 18 mm of table height, at least 40% agreeing within 30 mm, and median clean absolute residual at most 15 mm. All 32 anchors passed. This screen does not certify edge alignment.

*Promotion decomposition.* An exact symmetric decomposition attributes 5.10 pp of the 6.37 pp pooled boundary-minus-interior promotion gap to the larger share of one-vote starts, 0.68 pp to different one-vote conversion (42.53% vs. 35.13%), and 0.60 pp to zero-vote starts. Foreground-side sites are promoted more often than background-side sites (8.81% vs. 3.01% pooled) in all seven sensor conditions.

#heading(numbering: none)[Appendix B. Vote thresholds and operating points]
#figure(
  image("fig_tradeoff.svg", width: 100%),
  caption: [Boundary operating points for free cutoffs from 5 (A) or 15 (B) to 60 mm, with a 15 mm surface-hit veto. Large markers show 15 mm. A: original rule on all five captures; the outlined square is the 40 mm comparison. B: original veto (dotted, filled markers) versus the neighborhood veto (solid, open markers) on the three TUM captures.],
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
  caption: [Operating points on the five evaluation captures.],
) <tab:ops>

Changing the vote count or cutoff mostly moves the decision along a shared trade-off. On the evaluation captures, 2-of-4 at 40 mm nearly matches 2-of-2 at 15 mm on both endpoints, but that match cannot be chosen from development data: the closest development match (60 mm) gave 3.28% disagreement and 16.06% detection on evaluation, both below baseline, and 2.70%, 6.71% and 3.89% disagreement on the three TUM recordings. Relative to 2-of-2, 3-of-4 changed disagreement by −0.36 pp (−1.36 to +0.51) and detection by +1.59 pp (+0.24 to +3.24); the detection gain comes from GraspNet (TUM alone: −0.97 and +0.08 pp). The center veto lowered the five-capture fixed-quorum increase from +5.73 to +4.59 pp (veto effect −1.14 pp, −1.25 to −1.03). On TUM, neighborhood 2-of-4 beat the original 2-of-2 on both boundary endpoints: −1.71 pp disagreement (−2.67 to −0.61) and +2.08 pp detection (+0.58 to +3.63).

#heading(numbering: none)[Appendix C. Reference choice]
Two held-out clean views must agree within 10 mm of a surface probe for it to pass the reference cross-check. On TUM, where 669–2,458 probes per recording pass, the fixed-quorum increase vanishes (−0.09 pp; range −0.52 to +0.45). GraspNet retains only 4–19 probes per direction. Selection alone changes the result and cannot resolve the discarded cases.

HILO [7] supplies separately scanned object meshes with fitted poses. At one elevation we use three anchor arcs per scene, pairing ±45° witnesses and adding ±90° witnesses. On shared pixels we compare measured and fitted-mesh backprojection under each of two edge masks (Table 3). All six measured-depth changes are positive, while mesh-depth changes are mixed. On sensor-defined edges the absolute sensor–mesh depth gap has a median of 23.83, 24.00 and 48.37 mm; keeping only gaps of at most 15 mm shrinks the measured-depth increases to +3.67, +2.43 and +7.83 pp. In a separately surveyed Bonn scene [8], projected scanner depths differed from RGB-D by a median of 32 mm on interiors, too coarse to judge 15 mm edge calls.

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
  caption: [Same-camera HILO comparison: 2-of-4 minus 2-of-2 in reference disagreement.],
) <tab:hilo>

#heading(numbering: none)[Appendix D. Veto window and tolerance]
We varied only the veto: any valid witness pixel in a $k times k$ window within $plus.minus$tol of the probe depth cancels the free call, with free votes and $q = 2$ unchanged. On the TUM evaluation recordings, spatial support rather than depth tolerance removes the growth (Table 4). A larger window or tolerance lowers both disagreement and detection along one frontier: at six views, 5 × 5 at 10 mm gives 31.6% boundary and 63.1% interior detection at 2.81% and 0.57% disagreement, against 34.1%, 60.4%, 3.87% and 0.63% for 3 × 3 at 15 mm. We kept 3 × 3 because the free vote already reads that neighborhood. On the development recording every window shrinks the rise but none removes it (3 × 3 at 15 mm: 4.81%, 8.57%, 8.26% at two, four and six views).

#figure(
  table(columns: (auto, auto, 1fr, 1fr), align: (left, left, right, right),
    rule,
    [*Window*], [*Tol (mm)*], [*$n = 4$ (pp)*], [*$n = 6$ (pp)*], table.hline(stroke: 0.4pt),
    [1 × 1], [10], [+6.71 (5.51, 8.04)], [+6.83 (5.66, 8.14)],
    [1 × 1], [15], [+3.48 (2.41, 4.69)], [+2.39 (1.40, 3.48)],
    [1 × 1], [25], [+1.42 (0.56, 2.45)], [+0.45 (−0.33, 1.30)],
    [3 × 3], [10], [+1.81 (0.85, 2.90)], [+0.51 (−0.34, 1.42)],
    [3 × 3], [15], [+0.64 (−0.25, 1.65)], [−0.72 (−1.50, 0.11)],
    [3 × 3], [25], [+0.03 (−0.67, 0.90)], [−0.92 (−1.54, −0.24)],
    [5 × 5], [10], [+0.37 (−0.40, 1.34)], [−0.67 (−1.35, 0.06)],
    [5 × 5], [15], [−0.02 (−0.72, 0.87)], [−0.95 (−1.63, −0.29)],
    [7 × 7], [15], [−0.01 (−0.58, 0.69)], [−0.66 (−1.23, −0.15)],
    rule,
  ),
  caption: [Veto window ablation on the three TUM evaluation recordings: change in boundary disagreement from $n = 2$, with paired 95% intervals.],
) <tab:window>
