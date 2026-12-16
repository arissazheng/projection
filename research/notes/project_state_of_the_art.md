# Room Explorer: State of the Art and Differentiation (as of 2026-12-08)

Scope: works resembling "phone video -> 3DGS room -> browser walk-through with MediaPipe hand gestures -> text-prompted object segmentation -> drag objects, with a support graph so supported objects come along, plus a depth-based gap veto (and our finding that more depth views can hurt the veto at object edges, with a fix)."

Verification legend: **[V]** = page fetched and read in this session; **[S]** = from search-result snippets/summaries only (not opened); **[K]** = from prior knowledge, link not re-opened this session. x.com / Instagram / YouTube were not fetched; no specific tweets or videos were confirmed (see Gaps).

## 1. Gesture-controlled navigation of splats / NeRFs (web and XR)

### Takeaway
Webcam MediaPipe gestures driving a three.js/Spark splat walkthrough already exist as hobby projects in 2026 (closest: "Bellevue Home"), and XR headsets already offer pinch-to-grab of whole splats. What we did not find: webcam gestures that select and move individual segmented objects inside a splat room. Gesture navigation alone is not novel.

### Cited Findings
- **bellevue-home-materialize (GitHub, 2026, 0 stars) [V]**: a webcam MediaPipe Tasks hand-landmarker drives a walk through a Gaussian-splat house in three.js + Spark (World Labs renderer). Both hands open = walk forward ("walls steer you around"). One fist + one open = turn. Both fists = stop. A held thumbs-up toggles between an empty scan and a staged scan with a shader "materialize" wave. It builds a 5 cm walkable map from walls and floor and aligns two scans with RANSAC, FFT and ICP. It has no object segmentation or object moving. The credits say it was built with Claude Code. — [GitHub](https://github.com/paolotosolini/bellevue-home-materialize)
- **sensai-off-axis [S]**: a splat viewer driven by webcam head tracking (MediaPipe Face Landmarker) for a "Johnny Chung Lee" head-coupled perspective effect, rendered with Spark on three.js. — [GitHub](https://github.com/V4C38/sensai-off-axis)
- **WeGetAround forum R&D demo [S]**: webcam hand tracking on splat models. A one-hand pinch rotates the model, a two-hand pinch scales it, and head tracking gives a parallax "window". This is object-viewer manipulation, not room navigation or per-object editing. — [Forum post](https://www.wegetaroundnetwork.com/topic/21527/page/1/rd-interactive-3d-gaussian-splatting-ai-face-tracking--hand-gesture/)
- **VROS "Splat" app PR (Quest, Spark renderer) [S]**: one-hand pinch-drag moves the view, fist-and-twist spins the splat like a turntable, and pinch-and-move "grabs the world." It works on the whole splat, not on segmented objects. — [GitHub PR](https://github.com/SirJoeYama/VROS/pull/20)
- **walk-into-memory (Apple Vision Pro) [S]**: turns a photo into a splat, converts it to SPZ, and renders it on visionOS. A two-hand pinch moves, rotates and scales the whole scene. — [GitHub](https://github.com/xibihe/walk-into-memory)
- **GSVision Viewer (Quest store) [S]**: uses controllers, not hands, to move, rotate and scale. — [Meta](https://www.meta.com/experiences/gsvision-viewer/1075611238978383/)
- **Spark renderer (World Labs) [S]**: a Show HN commenter notes a WebXR demo where hand tracking lets you "touch" splats. — [HN](https://news.ycombinator.com/item?id=44249565)
- Generic MediaPipe gesture-to-keystroke and mouse projects are plentiful. For example, one uses an EMA (exponential moving average) on the index fingertip to reduce jitter. — [GitHub](https://github.com/MaciejZiel/hand_gesture_control)

### Inferences
- "MediaPipe + Spark/three.js + splat walk-through" is an established hobby pattern by late 2026, and Bellevue Home matches our navigation layer almost exactly. Our open-palm look / index-forward scheme differs only in mapping, so navigation should be framed as infrastructure, not as the contribution.
- Headset demos manipulate the whole splat. Selecting and moving one object inside a reconstructed room with bare-webcam gestures appears unaddressed in what we found.

### Gaps
- No X/Twitter, Instagram or YouTube posts were verified, because those sites were not fetched. Viral demos of "MediaPipe + splats" very likely exist on X; the team should search X manually ("mediapipe gaussian splat", "hand tracking splat") and cite anything found.

## 2. Phone-scan-to-editable-room apps and splat editing tools

### Takeaway
Consumer apps edit rooms as CAD/RoomPlan proxies (IKEA Kreativ erases items in a photo replica; RoomPlan-based apps move box furniture). Splat editors (SuperSplat, LichtFeld, Polycam) do selection, crop and delete. Research (Gaussian Grouping, SAGA, GaussianEditor, 3DSceneEditor) segments and moves splat objects. The closest open-source match, "gaussian-splats-to-3d-scenes" (2026), rearranges segmented room objects by text or voice, but it places objects through LLM-stated relations. It has no carry-along support and no gestures.

### Cited Findings
- **Soorya2201/gaussian-splats-to-3d-scenes (GitHub, 2026, 1 star) [V]**:
  - **Pipeline:** loads a splat `.ply`, renders orbit views, auto-masks with SAM2, back-projects and clusters the masks across views into 3D objects, and labels them with a VLM (Qwen2.5-VL).
  - **Editing:** a text LLM turns instructions into relations such as "lamp on_top_of table", and a deterministic resolver places objects from bounding boxes. Voice input uses the Web Speech API, and the frontend is React Three Fiber.
  - **Rendering:** the room is an immutable background, and objects are composited on top (an image-to-3D path uses FLUX).
  - **Not stated:** the README does not say that supported objects move with their support, and it mentions no gestures. This is the single closest project to our editing half. — [GitHub](https://github.com/Soorya2201/gaussian-splats-to-3d-scenes)
- **Lund University master's thesis [S]**: reconstructs a living room as a splat, segments furniture with SAM across views, and fuses the masks into 3D so objects can be removed or moved, in Unity on Meta Quest 3. — [LUP PDF](https://lup.lub.lu.se/luur/download?func=downloadFile&recordOId=9199135&fileOId=9199941)
- **IKEA Kreativ (2022 US launch; Australia 2024) [S]**: AI and computer vision build a room replica from a photographic wide-angle scan, and you can click outlined items to erase them. The LiDAR "Full Room Scan" starts empty. It places IKEA catalog items; it does not move your own objects. — [IKEA US newsroom](https://www.ikea.com/us/en/newsroom/corporate-news/ikea-launches-new-ai-powered-digital-experience-empowering-customers-to-create-lifelike-room-designs-pub58c94890), [IKEA FAQ](https://www.ikea.com/us/en/customer-service/knowledge/articles/g5dc7429-6f50-4e9c-9fd6-g0343d0c5gcc.html), [Engadget](https://www.engadget.com/ikea-ar-app-lets-you-preview-its-furniture-in-your-own-house-130004284.html)
- **RoomPlan-based apps (Room Scanner, Home Design LiDAR, Floor Plan App, MyPlace3D) [S]**: LiDAR scans detect furniture as parametric boxes that you can drag, rotate and resize. The edits are on proxies, not photoreal captured appearance. — [Room Scanner](https://roomscanner.app/), [Home Design LiDAR](https://apps.apple.com/us/app/home-design-lidar-3d-scanner/id1667566071), [MyPlace3D](https://myplace3d.com/)
- **Voxelio (iPhone) [S]**: trains splats on device and also produces RoomPlan models with furniture. We saw no evidence of moving furniture inside the splat. — [voxelio.app](https://www.voxelio.app/)
- **Polycam [S]**: its splat tools crop, rotate and scale for cleanup, not object rearrangement. — [Polycam](https://poly.cam/tools/gaussian-splatting)
- **SuperSplat (PlayCanvas) [S]**: has sphere and box selection plus a gizmo, and transforms whole splats in the Scene Manager. We found no semantic segment-and-move feature. — [PlayCanvas docs](https://developer.playcanvas.com/user-manual/gaussian-splatting/editing/supersplat/editing-splats)
- **LichtFeld Studio [S]**: open-source local tool for 3DGS training and editing, with paint-and-delete of splats. — [lichtfeld.io](https://lichtfeld.io/)
- **Gaussian Grouping (ECCV 2024) [S]**: gives each Gaussian an identity encoding supervised by SAM masks, which enables removal, inpainting and recomposition. — [arXiv 2312.00732](https://arxiv.org/abs/2312.00732)
- **SAGA, Segment Any 3D GAussians [S]**: promptable 3D segmentation from 2D prompts in about 4 ms. — [arXiv 2312.00860](https://arxiv.org/html/2312.00860v2)
- **3DSceneEditor (Dec 2024) [S]**: text-instructed object movement and removal in splat scenes. — [arXiv 2412.01583](https://arxiv.org/pdf/2412.01583)
- **ArtisanGS (2026) [S]**: interactive tools for selecting splats, and argues that AI grouping methods need long training. — [arXiv 2602.10173](https://arxiv.org/html/2602.10173)
- **GaussianEditor (CVPR 2024) [K]**: text-guided splat editing, including deletion and inpainting. — [arXiv 2311.14521](https://arxiv.org/abs/2311.14521)

### Inferences
- "Segment an object in a splat room and move it" is well covered, both in research and in at least two 2025–2026 hobby or thesis systems. Our text-prompted segment-and-drag is therefore table stakes.
- Products split into two camps. Photoreal capture (Polycam, Luma, Scaniverse) does not offer semantic rearrangement. Rearrangement apps (RoomPlan, IKEA) lose the photoreal capture of your own objects. Our system sits between them, but so does the Soorya2201 repo.

### Gaps
- We did not confirm whether Luma AI, Scaniverse, or Apple Object Capture added object-level rearrangement by late 2026; they did not show up in searches.
- We did not find any Google or Meta "redesign your room" product demo in this session.

## 3. Physics- and support-aware editing (the carry-along mug-on-tray behaviour)

### Takeaway
Support inference is a classic RGB-D problem: Silberman et al. (ECCV 2012) inferred support relations, and point-cloud follow-ups continue to 2024. Physics in splats (PhysGaussian, VR-GS, GS-Verse) simulates deformation and dynamics of segmented objects. We found no system, research or hobby, that infers support edges from geometry and depth in a captured splat room and uses them so that dragging a supporter carries its supported objects in an interactive editor. We also found none with an explicit depth "gap veto" or an analysis of how multi-view depth voting fails at object edges. This is our most defensible novelty, although the search cannot prove absence.

### Cited Findings
- **Silberman, Hoiem, Kohli, Fergus, "Indoor Segmentation and Support Inference from RGBD Images" (ECCV 2012) [S]**: parses scenes into floor, walls, supporting surfaces and objects, and infers who supports whom with an integer program on NYUv2 (1,449 images, 464 scenes). — [NYU PDF](https://cs.nyu.edu/~fergus/datasets/indoor_seg_support.pdf), [MSR](https://www.microsoft.com/en-us/research/?p=328028)
- **"On Support Relations and Semantic Scene Graphs" (2016) [S]**: combines support with semantics into scene graphs, reports better support accuracy on NYUv2, and lists robot use as future work. — [arXiv 1609.05834](https://arxiv.org/pdf/1609.05834)
- **"On Support Relations Inference and Scene Hierarchy Graph Construction from Point Cloud in Clustered Environments" (2024) [S]**: support inference on point clouds that builds a hierarchy graph. — [arXiv 2404.13842](https://arxiv.org/pdf/2404.13842)
- **Gupta & Hoiem et al., ICCV 2013 support work [S]**: — [PDF](https://dhoiem.cs.illinois.edu/publications/iccv2013_support.pdf). Authorship is inferred from the URL; the PDF was not opened.
- **VR-GS (SIGGRAPH 2024) [S]**: a VR system that goes from reconstruction and segmentation through multi-view inpainting to physics editing. XPBD drives a mesh that deforms the Gaussian kernels, and the paper compares against PhysGaussian. — [arXiv 2401.16663](https://arxiv.org/html/2401.16663v2)
- **GS-Verse (2025) [S]**: mesh-based splats for physics-aware VR interaction. — [arXiv 2510.11878](https://arxiv.org/html/2510.11878v2)
- **PhysGaussian (CVPR 2024) [K]**: MPM simulation directly on Gaussians. — [arXiv 2311.12198](https://arxiv.org/abs/2311.12198)
- **Splat rearrangement and change detection, mostly robotics [S]**:
  - CubifyGS (2026) handles rigid-object rearrangement with object templates: [arXiv 2606.28720](https://arxiv.org/pdf/2606.28720).
  - 3DGS-CD detects which objects moved: [arXiv 2411.03706](https://arxiv.org/pdf/2411.03706).
  - SplatR does goal-state visual rearrangement and notes prior graph-encoded object interactions: [arXiv 2411.14322](https://arxiv.org/pdf/2411.14322).
  - None of these mentions stacking or carry-along in the snippets we saw.
- **Scene-graph-constrained placement in splats, driving domain [S]**: SIMSplat refines related agents after an edit ([arXiv 2510.02469](https://arxiv.org/html/2510.02469)). A detection-data generator places objects as rigid scene-graph nodes with collision and feasibility checks ([arXiv 2504.16740](https://arxiv.org/pdf/2504.16740)).
- The Soorya2201 repo has an "on_top_of" relation, but the LLM sets it as a placement target. It is not inferred from geometry and not propagated when a supporter moves. — [GitHub](https://github.com/Soorya2201/gaussian-splats-to-3d-scenes) [V]

### Inferences
- The new combination is: support inferred from reconstructed geometry and depth (a 2012-era idea), applied to photoreal splat editing (a 2024-era medium), as an interactive carry-along behaviour, with a precision-oriented veto. Our edge finding (more views can make the veto worse at object boundaries) is a small but concrete negative result that existing systems do not report.
- Related work should cite Silberman 2012 as the root of "support inference" and VR-GS and PhysGaussian as "physics in splats." Our framing: we use lightweight symbolic support rather than full simulation, which suits a browser.

### Gaps
- We did not exhaustively check 2025–2026 papers on "physically plausible scene rearrangement" in mesh or CAD scene-synthesis work (for example, LLM layout generators with support constraints). A quick arXiv search for "support graph" plus "scene editing" is recommended before submission.
- No demo of "move the table and its contents follow" in a splat was found. The search cannot prove that none exists on X or YouTube.

## 4. Projection-mapping and room-scale gesture installations

### Takeaway
RoomAlive (MSR, UIST 2014) is the canonical "room becomes interactive via projector + depth camera" system. It is relevant as an artistic precedent: it changes the real room, whereas we change a digital twin. Nothing found combines a projected or physical room with an editable splat twin.

### Cited Findings
- **RoomAlive (UIST 2014) [S]**: projector-depth camera units that auto-calibrate into a unified room model. Users "touch, shoot, stomp, dodge and steer" projected content. There are four game prototypes and an open-source RoomAlive Toolkit. — [MSR project](https://www.microsoft.com/en-us/research/project/roomalive/), [paper page](https://microsoft.com/en-us/research/?p=168386)
- **Room2Room (CSCW 2016) [S]**: extends RoomAlive to life-size projected telepresence. — [PDF](https://microsoft.com/en-us/research/wp-content/uploads/2016/06/Room2Room_CSCW2016-2.pdf)
- **Hermannsdenkmal splat museum display (kreativ.institute) [S]**: an interactive splat in a museum, navigated with keyboard and mouse, not gestures. — [kreativ.institute](https://kreativ.institute/en/projekte-und-beitraege/gaussian-splat/hermannsdenkmal)

### Inferences
- Projection mapping is likely out of scope for one week. Its value here is as framing: RoomAlive augments the real room, and we let you rearrange a photoreal copy of it.

### Gaps
- The search returned no Lightform information. We found no verified 2025 gallery or festival installation that uses gesture-controlled splats.

## 5. What would feel novel or surprising, and 3–5 differentiation angles (achievable in about 1 week, by Dec 15, 2026)

### Takeaway
Navigation by gesture and segment-and-move are already done (Bellevue Home; Soorya2201; Lund thesis; Gaussian Grouping and SAGA). The defensible contribution is physical common sense in a casual capture: the support graph, the gap veto, and the edge-view failure and its fix. That should lead the pitch, backed by small quantitative evidence and one memorable demo.

### Cited Findings (basis for the angles)
- The closest systems lack carry-along support and object-level gesture manipulation: Bellevue Home navigates only ([GitHub](https://github.com/paolotosolini/bellevue-home-materialize)), and Soorya2201 uses LLM-set relations without propagation ([GitHub](https://github.com/Soorya2201/gaussian-splats-to-3d-scenes)).
- Silberman et al. inferred support from single RGB-D frames, not a multi-view splat, and did not use it for editing ([NYU PDF](https://cs.nyu.edu/~fergus/datasets/indoor_seg_support.pdf)).
- Physics-in-splats systems (VR-GS, PhysGaussian) need meshes or simulation and target VR or desktop GPUs ([arXiv 2401.16663](https://arxiv.org/html/2401.16663v2)).

### Inferences: differentiation angles
1. **"Physical common sense for a phone scan" as the headline.** Lead with the support graph plus gap veto, not with gestures. Deliverable: hand-label support edges (for example, 30–60 pairs) in 2–3 captured rooms. Report precision and recall of support edges for (a) contact only, (b) contact plus single-view veto, (c) all-views veto, and (d) our edge fix. This turns the "more views can hurt at edges" finding into a crisp table and figure, which no closest work reports. Effort: 1–2 people, 3–4 days.
2. **Gesture-grab of individual objects with carry-along, not only navigation.** Add a pinch to grab, move and release the object under the fingertip ray, keeping open palm and index-forward for navigation. A side-by-side clip against Bellevue Home-style navigation-only and a viewer with no support (mug floats in mid-air after the tray moves) makes the gap visible in 10 seconds. Effort: 1 person, 2–3 days.
3. **A "subvert" demo: physically impossible rooms made deliberately.** Let the user toggle the support graph: gravity on keeps stacks together, gravity off sends objects drifting. Alternatively, have "yank" gestures above a velocity threshold leave the mug behind, a tablecloth-trick joke. This plays on the course's "unexpected" criterion and reuses the existing support graph. Effort: 1 person, 2 days.
4. **"Tidy my room" or "messify my room" by voice or text plus gesture.** Connect the text-prompted segmentation to a one-word command (for example, "tidy": snap supported stacks onto the desk or shelf). The support graph guarantees that stacks move as units. This contrasts with Soorya2201, where an LLM places single objects through relations. Effort: 1–2 days if segmentation is already in place. This is an inference about effort, not a verified estimate.
5. **Show the holes honestly ("ghosts").** When an object moves, render where it was (unobserved floor or table) as a translucent ghost instead of a quick inpaint. It turns a known splat limitation (missing geometry under objects) into a visual explanation of what the camera never saw, and it is cheap since it only re-renders the original Gaussians at low opacity. Effort: under 1 day.

Suggested positioning sentence (inference): "Prior systems either let you walk through a photoreal splat by gesture (Bellevue Home, VROS Splat) or segment and move individual splat objects (Gaussian Grouping, SAGA, 3DSceneEditor, gaussian-splats-to-3d-scenes). None that we found infer what rests on what, so moving a tray strands the mug in mid-air. Room Explorer adds a geometry-derived support graph with a depth gap veto, and shows that naive multi-view depth checking degrades at object edges, which our fix corrects."

### Gaps
- Novelty claims rest on about 14 searches plus 2 full page reads. Absence of evidence is not proof. Before the deadline, the team should manually search X and YouTube for "gaussian splat move object hand tracking", and arXiv for "support graph" plus "gaussian splatting".
