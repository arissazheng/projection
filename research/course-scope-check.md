# Scope check: CS180/280A final project vs. the course criteria

Because the team includes graduate students, it is graded to the 280A standard: a 4-page workshop-style paper (website strongly encouraged) and a 2-minute presentation, graded mostly on how compelling and credible it is.

## Where the project stands

The project has two layers:

1. **Room Explorer (the cool part).** Film your room with a phone, get a walkable 3D copy (Gaussian splats), steer it with hand gestures, and pick up and move segmented objects. This passes the "explain it to your grandparent" test on its own.
2. **The workshop paper (the rigorous part).** When you move a tray, should the mug on it come along? The editor can veto "the mug rests on the tray" if depth cameras see empty space at the contact. The paper audits that free-space check.

| Course criterion | Status | Notes |
|---|---|---|
| Simple idea, cool results | **Gap** | The paper never shows the room, the gestures, or a carried object. Every figure is a rate plot. A reader would not know Room Explorer exists. |
| Grandparent test | **Fails for the paper; passes for the demo** | "More cameras can make the computer more wrong about what's touching what, and here's the one-line fix" can work, but only with a picture. |
| Hiring-manager test | **Improved** | The paper now has a concrete engineering result: the neighborhood veto (below). A reader will still ask "what did you build?" |
| Prior work | **OK** | Fusion, OctoMap, MVS consistency and mixed-pixel references are covered. |
| Don't oversell | **Very strong** | If anything over-hedged. |
| Data quality | **Good** | Public TUM, GraspNet, HILO and Bonn data, reproducible from checked-in counts. |
| 4-page paper | **Met** | Main text ends on page 4; references continue onto page 5. |
| Project website | **Missing** | Your github.io already hosts projects 0–4. A final-project page there would be the natural place for the visuals. |
| Names on the report | **Fix** | The PDF says "Anonymous submission". The course report needs your team's names. |

## Gesture control: what the work does and doesn't show

Nothing in the paper or the repository measures gesture control: no recognition accuracy, latency, task time or user data. The "new understanding" the work supports is about the **geometry behind a gesture edit**: deciding what should move when you move something. Specifically:

- **More cameras is not automatically safer.** Under a fixed two-vote rule, four views disagree with the reference more often than two at object edges (+5.7 pp).
- **Why.** About 21–23% of witness lookups at edges fail a smoothness filter. That filter was written for free votes, but it also throws away cameras that *do* see the surface, so they can't veto.
- **The fix.** If any pixel in a witness's 3 × 3 lookup sees the queried surface, let it veto. On TUM this removes most of the effect (+5.39 → +0.64 pp). It also beats the original rule's best detection at equal or lower disagreement in most rule/region comparisons, on both the development and evaluation recordings.

That is a real, explainable improvement. But it concerns what gets carried, not how well the gestures work. Present it that way, or you risk the "details don't match the story" penalty.

## Recommended reframe

> "We turn a phone video of your room into a 3D space you can walk through and rearrange with your hands. When you grab a tray, the mug on it should come along, so the system has to decide from depth cameras what is resting on what. We expected more cameras to make that decision safer. At object edges they made it worse. We traced why and found a one-line fix."

Concretely, before 12/15:

1. **Teaser figure on page 1.** Room Explorer screenshot with the gesture inset, plus a before/after of a tray move. This needs your saved scenes (the LFS `.ply` files), which I can't download here.
2. **Half a page on the system.** Reconstruction, segmentation, gesture mapping, support graph. Free the space by moving HILO details and the cross-check to the supplement.
3. **Website page.** Embed the demo video, the two figures, and a one-paragraph story.
4. **Optional gesture claim, smallest credible version.** Record each of the 4 teammates doing each gesture (look / forward / stop) about 20 times. Report the recognition rate and latency of the open-palm / index-finger classifier. Frame it as a pilot, not a user study.
5. **2-minute talk.** Demo clip (30 s), then the "more cameras made it worse" plot, then the fix (Figure 2B), then a one-line caveat.

## What was not done

- **Supplement not rebuilt.** Its source isn't in the repository. The main paper cites its background-side trace example. Its "Crossed LOO" column header still needs a gloss.
- **Neighborhood veto is TUM only.** I could not rerun it on GraspNet, which needs a Google Drive download, or on HILO. It was also designed after seeing the evaluation results. The paper states both.
