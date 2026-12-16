"""Find interactable objects in a trained room scene.

SAM 3 segments + tracks text-prompted objects across the aligned video frames, then
depth-checked voting assigns each Gaussian splat to an object (or background).
Each object then grows into the connected splats the views never showed as anything else
(its back, underside and inside), so moving it carries all of it, but never onto the
room's flat surfaces (walls, counters, floor). Objects that are one thing found twice
merge; objects whose splats form separate clusters split; and detections SAM 3 barely
saw are dropped, so every movable object is one whole thing.

Usage: python -m room_explorer.segment ROOM_EXPORT
Outputs: objects.json, labels.npy, object_XX_<label>.ply, scene_without_objects.ply, preview.jpg
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .fill_holes import fill_objects
from .ply import read_ply, write_ply
from .scene_format import OBJECT_BACKGROUND, OBJECT_BACKGROUND_FILLED
from .train import load_dataset, log, require_cuda

DEFAULT_PROMPTS = ('mug, cup, bottle, bowl, plate, book, laptop, keyboard, phone, remote control, lamp, '
                   'pillow, blanket, chair, stool, backpack, bag, box, basket, plant, vase, picture frame, '
                   'clock, speaker, shoe, toy')

# ---------------------------------------------------------------- SAM 3

def resize_nearest(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize to (h, w). Rooms built from several captures can have frames whose
    undistorted sizes differ slightly, while SAM 3 needs one size per video window."""
    h, w = size
    rows = np.minimum((np.arange(h) + 0.5) * image.shape[0] / h, image.shape[0] - 1).astype(int)
    cols = np.minimum((np.arange(w) + 0.5) * image.shape[1] / w, image.shape[1] - 1).astype(int)
    return image[rows][:, cols]


def run_sam3(frames: list[np.ndarray], prompts: list[str], dtype_name: str, window: int = 40, overlap: int = 8):
    """Segment in overlapping windows (flat GPU memory). Returns per-frame int32 label maps (-1 = none),
    per-track info, and 2D-overlap merge pairs (same object seen twice, within or across windows)."""
    import torch
    from transformers import Sam3VideoModel, Sam3VideoProcessor

    dtype = {'float16': torch.float16, 'float32': torch.float32}[dtype_name]
    model = Sam3VideoModel.from_pretrained('facebook/sam3').to('cuda', dtype=dtype).eval()
    processor = Sam3VideoProcessor.from_pretrained('facebook/sam3')

    n = len(frames)
    h, w = frames[0].shape[:2]
    label_maps = [None] * n
    tracks: dict[int, dict] = {}
    pair_iou: dict[tuple[int, int], float] = {}
    stride = max(window - overlap, 1)
    starts = list(range(0, max(n - overlap, 1), stride))

    for wi, start in enumerate(starts):
        end = min(start + window, n)
        base = wi * 100000  # keeps track ids unique across windows
        clip = [f if f.shape[:2] == (h, w) else resize_nearest(f, (h, w)) for f in frames[start:end]]
        session = processor.init_video_session(video=np.stack(clip), inference_device='cuda',
                                               processing_device='cpu', video_storage_device='cpu', dtype=dtype)
        session = processor.add_text_prompt(inference_session=session, text=prompts)
        local: dict[int, np.ndarray] = {}
        with torch.inference_mode():
            for out in model.propagate_in_video_iterator(inference_session=session):
                res = processor.postprocess_outputs(session, out)
                i = start + out.frame_idx
                ids = [base + int(x) for x in res['object_ids'].tolist()]
                scores = res['scores'].float()
                if not torch.isfinite(scores).all():
                    raise FloatingPointError('non-finite SAM 3 scores')
                masks = res['masks']
                if masks.ndim == 4:
                    masks = masks[:, 0]
                masks = masks.bool()
                if masks.shape[-2:] != (h, w) and len(ids):
                    masks = torch.nn.functional.interpolate(masks[:, None].float(), size=(h, w), mode='nearest')[:, 0].bool()
                prompt_of = {base + int(oid): text for text, oids in res.get('prompt_to_obj_ids', {}).items() for oid in oids}

                labels = torch.full((h, w), -1, dtype=torch.int32, device=masks.device)
                areas = masks.flatten(1).sum(1) if len(ids) else torch.zeros(0)
                for k in torch.argsort(areas, descending=True).tolist():  # smaller (nested) objects win overlaps
                    if areas[k] == 0:
                        continue
                    labels[masks[k]] = ids[k]
                    t = tracks.setdefault(ids[k], {'prompt': prompt_of.get(ids[k], '?'), 'score': 0.0, 'frames': 0,
                                                   'best_frame': i, 'best_area': 0, 'max_area': 0})
                    t['score'] = max(t['score'], float(scores[k]))
                    t['frames'] += 1
                    t['max_area'] = max(t['max_area'], int(areas[k]))
                    if areas[k] > t['best_area']:
                        t['best_frame'], t['best_area'] = i, int(areas[k])
                # Same physical object found by two prompts (e.g. cup + mug) -> high mask overlap
                if len(ids) > 1:
                    flat = masks.flatten(1).float()
                    inter = flat @ flat.T
                    union = areas[:, None] + areas[None, :] - inter
                    iou = (inter / union.clamp(min=1)).cpu().numpy()
                    for a in range(len(ids)):
                        for b in range(a + 1, len(ids)):
                            if iou[a, b] > 0.5:
                                key = (min(ids[a], ids[b]), max(ids[a], ids[b]))
                                pair_iou[key] = max(pair_iou.get(key, 0.0), float(iou[a, b]))
                labels = labels.cpu().numpy()
                # Back to this frame's own size, so voting projects with its own camera.
                local[i] = labels if frames[i].shape[:2] == (h, w) else resize_nearest(labels, frames[i].shape[:2])
                if i % 20 == 0:
                    log(f'SAM 3 frame {i + 1}/{n} (window {wi + 1}/{len(starts)}): {len(ids)} objects visible, {len(tracks)} tracks so far')
        del session
        torch.cuda.empty_cache()

        for i, lab in local.items():
            prev = label_maps[i]
            if prev is None:
                label_maps[i] = lab
                continue
            # Overlap frame: link tracks across windows by mask IoU; keep the earlier window's map.
            link_windows(prev, lab, pair_iou)

    del model
    torch.cuda.empty_cache()
    for i, m in enumerate(label_maps):
        if m is None:
            label_maps[i] = np.full(frames[i].shape[:2], -1, np.int32)
    return label_maps, tracks, pair_iou


def link_windows(prev: np.ndarray, new: np.ndarray, pair_iou: dict, thresh: float = 0.5) -> None:
    """Record (prev_id, new_id) pairs whose masks overlap with IoU > thresh in the same frame."""
    pids = [p for p in np.unique(prev) if p >= 0]
    nids = [q for q in np.unique(new) if q >= 0]
    for p in pids:
        pm = prev == p
        pa = pm.sum()
        for q in nids:
            qm = new == q
            inter = np.count_nonzero(pm & qm)
            if inter == 0:
                continue
            iou = inter / (pa + qm.sum() - inter)
            if iou > thresh:
                key = (int(min(p, q)), int(max(p, q)))
                pair_iou[key] = max(pair_iou.get(key, 0.0), float(iou))


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(b)] = self.find(a)


# ---------------------------------------------------------------- 3D voting

def splat_params(rows):
    def stack(prefix, n):
        return np.stack([rows[f'{prefix}{i}'] for i in range(n)], 1).astype(np.float32)
    means = np.stack([rows['x'], rows['y'], rows['z']], 1).astype(np.float32)
    return means, stack('scale_', 3), stack('rot_', 4), rows['opacity'].astype(np.float32)


def render_depth(gs, viewmat, K, w, h):
    import torch
    from gsplat import rasterization
    means, log_scales, quats, opacity_logit = gs
    depth, alpha, _ = rasterization(
        means=means, quats=torch.nn.functional.normalize(quats, dim=-1), scales=torch.exp(log_scales),
        opacities=torch.sigmoid(opacity_logit), colors=torch.zeros_like(means),
        viewmats=viewmat[None], Ks=K[None], width=w, height=h, render_mode='ED', packed=False)
    d = depth[0, ..., 0]
    return torch.where(alpha[0, ..., 0] > 0.5, d, torch.full_like(d, float('inf')))


def vote(means_np, gs_np, viewmats, Ks, label_maps, track_index, k, depth_tol, box_pad=0.25):
    """Each splat votes in every frame where its center is the visible surface.

    Returns two (splats x objects) count tables:
      votes[s, o]  frames where splat s was visible and inside object o's mask;
      chance[s, o] frames where splat s was visible and SAM 3 had object o in view near it
                   (inside o's mask box, padded by box_pad). SAM 3 tracks in windows and
                   misses objects in some frames, so a splat is judged only on the frames
                   where its object was actually detected, not on every frame it appears in.
    """
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    means = torch.from_numpy(means_np).to(dev)
    gs = tuple(torch.from_numpy(a).to(dev) for a in gs_np) if gs_np is not None else None
    n = len(means)
    votes = torch.zeros((n, k), dtype=torch.int16, device=dev)
    chance = torch.zeros((n, k), dtype=torch.int16, device=dev)
    max_id = max(int(m.max()) for m in label_maps) if label_maps else 0
    lut = torch.full((max(max_id, max(track_index, default=0)) + 2,), -1, dtype=torch.int64, device=dev)
    for tid, idx in track_index.items():
        lut[tid] = idx
    ones = torch.ones(n, 1, device=dev)
    one = torch.ones(1, dtype=torch.int16, device=dev)
    for f, labels_np in enumerate(label_maps):
        h, w = labels_np.shape
        V = torch.from_numpy(viewmats[f]).to(dev)
        K = torch.from_numpy(Ks[f]).to(dev)
        cam = torch.cat([means, ones], 1) @ V.T
        z = cam[:, 2]
        uv = cam[:, :3] @ K.T
        u = (uv[:, 0] / z.clamp(min=1e-6)).long()
        v = (uv[:, 1] / z.clamp(min=1e-6)).long()
        ok = (z > 1e-3) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        depth = render_depth(gs, V, K, w, h)
        idx = torch.nonzero(ok, as_tuple=True)[0]
        surf = depth[v[idx], u[idx]]
        visible = idx[torch.isfinite(surf) & ((z[idx] - surf).abs() <= depth_tol * surf + 1e-3)]
        lab = torch.from_numpy(labels_np.astype(np.int64)).to(dev)
        obj_map = torch.where(lab >= 0, lut[lab.clamp(min=0)], torch.full_like(lab, -1))
        vu, vv = u[visible], v[visible]
        obj = obj_map[vv, vu]
        hit = obj >= 0
        votes.index_put_((visible[hit], obj[hit]), one.expand(int(hit.sum())), accumulate=True)
        for o in torch.unique(obj_map[obj_map >= 0]).tolist():
            ys, xs = torch.nonzero(obj_map == o, as_tuple=True)
            y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
            py, px = (y1 - y0) * box_pad + 2, (x1 - x0) * box_pad + 2
            near = (vu >= x0 - px) & (vu <= x1 + px) & (vv >= y0 - py) & (vv <= y1 + py)
            chance[visible[near], o] += 1
    return votes.cpu().numpy(), chance.cpu().numpy()


def assign(votes, chance, min_views, min_fraction):
    """Label each splat with its most-voted object when the votes are frequent and consistent."""
    best = votes.argmax(1)
    rows = np.arange(len(votes))
    c = votes[rows, best].astype(np.int32)
    seen = chance[rows, best].astype(np.int32)
    good = (c >= min_views) & (c >= min_fraction * np.maximum(seen, 1))
    return np.where(good, best, -1).astype(np.int32)


def merge_columns(table, remap, k):
    """Sum count columns of merged groups: column g goes to remap[g] (dropped if -1)."""
    out = np.zeros((len(table), k), np.int32)
    for g, target in enumerate(remap[:table.shape[1]]):
        if target >= 0:
            out[:, target] += table[:, g]
    return out


def dissolve_blobs(means, labels, max_box=0.6):
    """Return labels with objects wider than max_box put back in the room.

    Tracks of different prompts that overlap in 2D are chained together, and a chain can
    span several appliances along a counter. Such an object is not one movable thing, and
    dragging it moves scattered pieces of its neighbours. Its splats return to the room;
    fill_columns lets the real objects take back the ones inside their own outline.
    Returns (labels, ids of dissolved objects).
    """
    labels = labels.copy()
    dropped = []
    for o in np.unique(labels[labels >= 0]):
        lo, hi = np.percentile(means[labels == o], [2, 98], axis=0)
        if (hi - lo).max() > max_box:
            labels[labels == o] = -1
            dropped.append(int(o))
    return labels, dropped

def merge_touching(means, labels, k, min_splats, touch=0.01, share=0.3, crumb=0.25):
    """Group objects that are one thing found twice (often under different prompts).

    Two objects merge when their boxes overlap and over `share` of the smaller one's
    splats lie within `touch` of the other's. A crumb (under `crumb` of the other's size)
    joins only the one object it touches most, so it cannot chain two neighbours together
    (a stray piece touching both the rice bag and the box in front of it). Objects left
    with fewer than min_splats splats are dropped. Returns the kept groups as lists of
    object indices.
    """
    from scipy.spatial import cKDTree
    sizes = np.bincount(labels[labels >= 0], minlength=k)
    keep = [o for o in range(k) if sizes[o] >= min_splats]
    boxes = {o: robust_box(means[labels == o]) for o in keep}
    trees = {o: cKDTree(means[labels == o]) for o in keep}
    uf = UnionFind()
    best_host = {}  # crumb -> (touch share, object it joins)
    for i, a in enumerate(keep):
        uf.find(a)
        for b in keep[i + 1:]:
            if box_overlap(boxes[a], boxes[b])[1] < 0.3:
                continue
            small, big = (a, b) if sizes[a] < sizes[b] else (b, a)
            d, _ = trees[big].query(trees[small].data, distance_upper_bound=touch)
            touching = np.isfinite(d).mean()
            if touching <= share:
                continue
            if sizes[small] < crumb * sizes[big]:
                best_host[small] = max(best_host.get(small, (0, None)), (touching, big))
            else:
                uf.union(a, b)
    for small, (_, big) in best_host.items():
        uf.union(small, big)
    groups = {}
    for o in keep:
        groups.setdefault(uf.find(o), []).append(o)
    return sorted(groups.values())


def find_planes(means, n_planes=14, tol=0.008, iters=600, sample=300_000, min_share=0.01, seed=0):
    """RANSAC the room's large flat surfaces (floor, counters, walls, backsplash).

    Returns (normal, offset) pairs, largest first, for planes holding at least min_share
    of a random sample of the given splats.
    """
    rng = np.random.default_rng(seed)
    pts = means[rng.choice(len(means), min(sample, len(means)), replace=False)].astype(np.float64)
    alive = np.ones(len(pts), bool)
    planes = []
    for _ in range(n_planes):
        P = pts[alive]
        if len(P) < 1000:
            break
        tri = P[rng.integers(0, len(P), (iters, 3))]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        length = np.linalg.norm(normals, axis=1)
        ok = length > 1e-9
        normals = normals[ok] / length[ok, None]
        offsets = -(normals * tri[ok, 0]).sum(1)
        probe = P[rng.choice(len(P), min(20_000, len(P)), replace=False)]
        best = (np.abs(probe @ normals.T + offsets) < tol).sum(0).argmax()
        inliers = np.abs(P @ normals[best] + offsets[best]) < tol
        center = P[inliers].mean(0)
        normal = np.linalg.svd(P[inliers] - center, full_matrices=False)[2][-1]
        inliers = np.abs(P @ normal + -(normal @ center)) < tol
        if inliers.sum() < min_share * len(pts):
            break
        planes.append((normal, -(normal @ center)))
        alive[np.nonzero(alive)[0][inliers]] = False
    return planes


def flat_surface(means, planes, tol=0.008, radius=0.03, min_neighbors=25, share=0.7):
    """Masks (loose, strict) of splats on the room's flat surfaces.

    loose: on a plane inside a densely filled patch of it. This also catches the parts of
    objects pressed against a wall, so it is what open-ended growth must never enter.
    strict: loose, and most of the neighbourhood is that plane. A row of bottles on the
    backsplash has most of its neighbours off the wall, so it is not strictly flat.
    """
    from scipy.spatial import cKDTree
    everything = cKDTree(means)
    flat = np.zeros(len(means), bool)
    strict = np.zeros(len(means), bool)
    for normal, offset in planes:
        near = np.nonzero(np.abs(means @ normal + offset) < tol)[0]
        if not len(near):
            continue
        on_plane = cKDTree(means[near]).query_ball_point(means[near], radius, return_length=True)
        around = everything.query_ball_point(means[near], radius, return_length=True)
        flat[near[on_plane >= min_neighbors]] = True
        strict[near[(on_plane >= min_neighbors) & (on_plane >= share * around)]] = True
    return flat, strict


def strip_surface(means, colors, labels, flat, radius=0.03, color_tol=0.08):
    """Return labels without the flat-surface splats that only rode along with an object's mask.

    A thin object (a knife, a mat) lies within the depth tolerance of the counter or floor
    under it, so that surface votes with it. Such a splat goes back to the room when its
    colour matches the unlabeled surface around it.
    """
    from scipy.spatial import cKDTree
    labels = labels.copy()
    surface = np.nonzero(flat & (labels < 0))[0]
    if not len(surface):
        return labels
    tree = cKDTree(means[surface])
    own = np.nonzero(flat & (labels >= 0))[0]
    for i, near in zip(own, tree.query_ball_point(means[own], radius)):
        if len(near) >= 5 and np.linalg.norm(colors[i] - np.median(colors[surface[near]], 0)) < color_tol:
            labels[i] = -1
    return labels


def footprint(points, cell=0.01, dilate=1):
    """Set of floor-plan (x, z) grid cells an object covers, grown by `dilate` cells."""
    ix = np.floor(points[:, 0] / cell).astype(np.int64)
    iz = np.floor(points[:, 2] / cell).astype(np.int64)
    steps = np.arange(-dilate, dilate + 1)
    cells = (ix[:, None, None] + steps[:, None]) * 1_000_003 + (iz[:, None, None] + steps[None, :])
    return np.unique(cells)


def in_footprint(points, cells, cell=0.01):
    keys = np.floor(points[:, 0] / cell).astype(np.int64) * 1_000_003 + np.floor(points[:, 2] / cell).astype(np.int64)
    return np.isin(keys, cells)


def floor_level(means, flat):
    """y of the floor (+y down): the 99th percentile of all splat heights, if flat splats lie
    there. The floor is the lowest thing in a room; on planes it is a small share next to
    counters and walls, so percentiles of flat splats alone land on a counter."""
    y = float(np.percentile(means[:, 1], 99))
    return y if (flat & (np.abs(means[:, 1] - y) < 0.02)).sum() >= 100 else None


def support_level(means, flat, pts, reach=0.3):
    """y of the flat surface right under an object (+y down), or None if there is none within reach."""
    bottom = np.percentile(pts[:, 1], 98)
    near = flat & np.all(np.abs(means[:, [0, 2]] - pts[:, [0, 2]].mean(0)) < 0.3, 1)
    near &= (means[:, 1] > bottom - 0.01) & (means[:, 1] < bottom + reach)
    idx = np.nonzero(near)[0]
    idx = idx[in_footprint(means[idx], footprint(pts))]
    return float(np.percentile(means[idx, 1], 10)) if len(idx) >= 20 else None


def touching(means, seeds, cand, step=0.015, budget=None):
    """The candidates (indices) reachable from the seed splats in hops of at most `step`."""
    from scipy.spatial import cKDTree
    if not len(cand):
        return cand
    tree = cKDTree(means[cand])
    seen = np.zeros(len(cand), bool)
    frontier = seeds
    while len(frontier) and (budget is None or seen.sum() < budget):
        hits = np.unique(np.array([j for near in tree.query_ball_point(means[frontier], step) for j in near], dtype=int))
        hits = hits[~seen[hits]]
        seen[hits] = True
        frontier = cand[hits]
    return cand[seen]


def fill_columns(means, labels, flat, strict, n, min_splats, base_gap=0.004, claimed=None, names=None,
                 votes=None, chance=None, reject_fraction=0.2, floor=None):
    """Give each object the unlabeled splats under it inside its own floor-plan footprint,
    down to just above the surface it stands on.

    When SAM 3 only outlined the top of a bottle, voting labels the top and the rest of
    the bottle stays in the room. Whatever sits in the same footprint between the counter
    and that top can only be the rest of the object. At its own height the footprint also
    reaches the wall right behind it, so there it only takes splats that an object of the
    same name had claimed before being dissolved as a chain (claimed: object index per
    splat, names: name per object), and that this object's own views did not clearly show
    outside its mask (visible with it at least 3 times, inside under reject_fraction of them).
    `floor` (y of the floor) is the support of anything standing within reach above it.
    """
    labels = labels.copy()
    filled = {}
    for o in range(n):
        own = np.nonzero(labels == o)[0]
        if len(own) < min_splats:
            continue
        pts = means[own]
        support = support_level(means, flat, pts)
        top, bottom = np.percentile(pts[:, 1], [2, 98])
        if floor is not None and 0 < floor - bottom < 0.3 and (support is None or support < floor - 0.03):
            # A bin standing on the floor can have a flat ledge of its own; if the floor shows
            # right around it, the floor is what it stands on.
            near_floor = np.nonzero((np.abs(means[:, 1] - floor) < 0.02)
                                    & np.all(np.abs(means[:, [0, 2]] - pts[:, [0, 2]].mean(0)) < 0.5, 1))[0]
            if in_footprint(means[near_floor], footprint(pts, dilate=10)).sum() >= 20:  # floor round it
                support = floor
        if support is None:
            continue
        free = (labels < 0) & ~strict & (means[:, 1] > bottom) & (means[:, 1] < support - base_gap)
        if claimed is not None:
            same = np.array([names[c] == names[o] for c in range(len(names))] + [False])
            reclaim = (labels < 0) & same[claimed] & ~strict & (means[:, 1] >= top) & (means[:, 1] <= bottom)
            if votes is not None:
                reclaim &= ~((chance[:, o] >= 3) & (votes[:, o] < reject_fraction * chance[:, o]))
            free |= reclaim
        free &= np.all(np.abs(means[:, [0, 2]] - pts[:, [0, 2]].mean(0)) < 0.5, 1)
        idx = np.nonzero(free)[0]
        idx = idx[in_footprint(means[idx], footprint(pts))]
        labels[idx] = o
        filled[o] = len(idx)
    return labels, filled


def claim_voted(means, labels, n, strict, votes, chance, names=None, min_votes=4, share=0.6, step=0.015):
    """Give each object the unlabeled splats inside its own floor-plan outline and height,
    touching it, that its own views clearly put in its mask (in at least `share` of the views that see them), unless they lie firmly on a
    wall or counter plane. Growth skips splats near any plane, so a kettle or a bottle
    standing against the backsplash otherwise keeps only the half away from it."""
    labels = labels.copy()
    claimed = {}
    for o in range(n):
        own = np.nonzero(labels == o)[0]
        if not len(own):
            continue
        pts = means[own]
        top, bottom = np.percentile(pts[:, 1], [2, 98])
        # Any detection of the same name counts: a long track that was dissolved as a chain
        # often holds the half of an appliance its own detection missed.
        cols = [c for c in range(len(names)) if names[c] == names[o]] if names is not None else [o]
        v, c = votes[:, cols], chance[:, cols]
        inside = ((v >= min_votes) & (v >= share * c)).any(1)
        cand = np.nonzero((labels < 0) & ~strict & inside
                          & (means[:, 1] >= top - 0.01) & (means[:, 1] <= bottom + 0.01)
                          & np.all(np.abs(means[:, [0, 2]] - pts[:, [0, 2]].mean(0)) < 0.5, 1))[0]
        cand = cand[in_footprint(means[cand], footprint(pts))]  # its own outline only: a detection
        # that wandered onto the next appliance in some views must not pull that one in
        took = touching(means, own, cand, step)
        labels[took] = o
        claimed[o] = len(took)
    return labels, claimed


def same_name_columns(o, part_names, columns, names):
    """An object's own detections plus every other detection of its name."""
    cols = set(columns[o])
    if names is not None:
        cols |= {c for c in range(len(names)) if names[c] == part_names[o]}
    return sorted(cols)


def solidify_floor_objects(means, opacity, labels, part_names, floor, kinds=('mat', 'rug', 'carpet'), least=0.8):
    """Make the splats of mats and rugs lying on the floor at least `least` opaque.

    Training could leave a mat half see-through, the floor under it filling in the look;
    moved, it shows the floor of wherever it lands through its holes. `opacity` holds
    logits and is changed in place. Returns {object: splats raised}."""
    if floor is None:
        return {}
    raised = {}
    logit = np.log(least / (1 - least))
    for o, name in enumerate(part_names):
        idx = np.nonzero(labels == o)[0]
        if len(idx) < 50 or not any(k in name.split() for k in kinds):
            continue
        if abs(np.percentile(means[idx, 1], 98) - floor) < 0.08:
            low = idx[opacity[idx] < logit]
            opacity[low] = logit
            raised[o] = len(low)
    return raised


def trim_tail(means, labels, n, spread=4.0, margin=0.02):
    """Send back to the room the far tail of an object: splats farther from its middle (in
    plan) than `spread` times its median distance plus `margin`. A streak of counter
    trailing off an oil bottle reaches ten times its width; a knife, long as it is, stays
    within about twice its median."""
    labels = labels.copy()
    trimmed = {}
    for o in range(n):
        idx = np.nonzero(labels == o)[0]
        if len(idx) < 50:
            continue
        xz = means[idx][:, [0, 2]]
        r = np.linalg.norm(xz - np.median(xz, 0), axis=1)
        off = idx[r > spread * np.median(r) + margin]
        labels[off] = -1
        trimmed[o] = len(off)
    return labels, trimmed


def closed_footprint(points, cell=0.01, close=5):
    """footprint() with its holes and gaps up to `close` cells filled."""
    from scipy import ndimage
    ix = np.floor(points[:, 0] / cell).astype(np.int64)
    iz = np.floor(points[:, 2] / cell).astype(np.int64)
    x0, z0 = ix.min() - close, iz.min() - close
    grid = np.zeros((ix.max() - x0 + close + 1, iz.max() - z0 + close + 1), bool)
    grid[ix - x0, iz - z0] = True
    grid = ndimage.binary_fill_holes(ndimage.binary_closing(grid, iterations=close))
    gx, gz = np.nonzero(grid)
    return np.unique((gx + x0) * 1_000_003 + (gz + z0))


def fill_inside(means, labels, part_names, columns, flat, strict, votes, chance, names=None,
                carry=("trash can",), above=0.15, reject_fraction=0.2, thin_height=0.08,
                floor=None):
    """Fill the holes in each object: take the unlabeled splats inside its own tight
    floor-plan outline and height that are on no plane and that its detections did not
    reject (seen with it at least 3 times, inside under `reject_fraction` of them).

    Objects named in `carry` (a bin with boxes stacked on it) also take everything in their
    outline up to `above` over their top, flat or not, so what rests on them moves too.
    Returns (labels, {object: splats added}).
    """
    labels = labels.copy()
    added = {}
    for o, name in enumerate(part_names):
        idx = np.nonzero(labels == o)[0]
        if len(idx) < 50:
            continue
        pts = means[idx]
        top, bottom = np.percentile(pts[:, 1], [2, 98])
        lift = above if name in carry else 0.0
        cand = (labels < 0) & (means[:, 1] >= top - lift) & (means[:, 1] <= bottom) \
            & np.all(np.abs(means[:, [0, 2]] - pts[:, [0, 2]].mean(0)) < 0.5, 1)
        if name not in carry:
            cand &= ~strict & ~flat
        cols = same_name_columns(o, part_names, columns, names)
        if cols:
            v, c = votes[:, cols].max(1), chance[:, cols].max(1)
            cand &= ~((c >= 3) & (v < reject_fraction * c))
        thin = bottom - top < thin_height and floor is not None and abs(bottom - floor) < 0.05
        if thin:
            # A mat on the floor: everything at its height inside its outline, holes closed, is the mat
            # (the masks miss much of a dark, thin object, so votes cannot be trusted).
            cand = (labels < 0) & (np.abs(means[:, 1] - (top + bottom) / 2) <= (bottom - top) / 2 + 0.01) \
                & np.all(np.abs(means[:, [0, 2]] - pts[:, [0, 2]].mean(0)) < 1.0, 1)
        cand = np.nonzero(cand)[0]
        cand = cand[in_footprint(means[cand], closed_footprint(pts) if thin else footprint(pts, dilate=0))]
        labels[cand] = o
        added[o] = len(cand)
    return labels, added


def trim_planes(means, labels, part_names, columns, strict, votes, chance, names=None, share=0.5,
                reach=0.02, joined_share=0.3):
    """Send back to the room each object's splats that lie firmly on a wall or counter
    plane unless its detections clearly held them (in `share` of the views that saw them):
    the tabletop under a knife, the tile behind a toaster.
    Returns (labels, {object: splats returned})."""
    from scipy.spatial import cKDTree
    tree = cKDTree(means)
    labels = labels.copy()
    trimmed = {}
    for o in range(len(part_names)):
        idx = np.nonzero((labels == o) & strict)[0]
        cols = same_name_columns(o, part_names, columns, names)
        if not len(idx) or not cols:
            continue
        v = votes[idx][:, cols].max(1)
        c = chance[idx][:, cols].max(1)
        weak = v < share * np.maximum(c, 1)
        # A plane splat whose neighbours are largely the room's own plane is the wall or
        # counter continuing under the object, however often the masks covered it.
        near = tree.query_ball_point(means[idx], reach)
        joined = np.array([np.mean((labels[n] < 0) & strict[n]) > joined_share for n in near])
        off = idx[weak | joined]
        labels[off] = -1
        trimmed[o] = len(off)
    return labels, trimmed


def drop_unseen(labels, part_names, names, votes, chance, min_chance=4, share=0.15):
    """Send back to the room the splats of each object that no detection of its name put in
    its mask: visible to it at least `min_chance` times and inside under `share` of them, for
    every column with that name. Filling and growth can drag counter texture along with a
    knife or bottle; its own views saw that texture outside it."""
    labels = labels.copy()
    dropped = {}
    for o, name in enumerate(part_names):
        own = np.nonzero(labels == o)[0]
        cols = [c for c in range(len(names)) if names[c] == name]
        if not len(own) or not cols:
            continue
        v, c = votes[own][:, cols].astype(np.float32), chance[own][:, cols].astype(np.float32)
        seen = (c >= min_chance) & (v >= share * c)
        looked = (c >= min_chance).any(1)
        out = own[looked & ~seen.any(1)]
        labels[out] = -1
        dropped[o] = len(out)
    return labels, dropped


def fill_flat_holes(means, colors, labels, n, votes=None, chance=None, max_height=0.08, cell=0.01,
                    band=0.03, ring=0.05, min_outline=400, min_holes=0.3, reach=0.3, step=0.015,
                    spread=1.0, edge=3, close=6, voted=0.5):
    """Fill the holes in thin flat objects (mats, rugs).

    SAM 3 often misses strips of a mat lying on the floor, so it moves with holes, or
    splitting cuts it there and the cut-off piece goes back to the room. For each object
    under max_height thick:
    - take back unlabeled splats at its height nearby that its own views put in it;
    then, only for a wide outline with many holes (a mat, not a knife or plate):
    - close its floor-plan outline and take every unlabeled splat inside it at its height,
      except along the edge, where the outline may reach onto the floor and colour decides
      (a splat's base colour is a poor guide inside: many with a floor-coloured base still
      render as the mat);
    - spread over touching splats outside it whose colour is nearer the mat's than the
      floor's just around it.
    The PLY convention is +y down.
    """
    from scipy import ndimage
    from scipy.spatial import cKDTree
    labels = labels.copy()
    filled = {}
    for o in range(n):
        own = labels == o
        if own.sum() < 100:
            continue
        pts = means[own]
        top, bottom = np.percentile(pts[:, 1], [2, 98])
        if bottom - top > max_height:
            continue
        if votes is not None:
            # Splitting can cut a mat where SAM 3 missed a strip of it, and the cut-off piece
            # goes back to the room: take back the splats nearby that its own views put in it.
            column = int(np.argmax(votes[own].sum(0)))
            near = (labels < 0) & (means[:, 1] >= top - band) & (means[:, 1] <= bottom + band) & \
                   (np.abs(means[:, 0] - pts[:, 0].mean()) < np.ptp(pts[:, 0]) / 2 + reach) & \
                   (np.abs(means[:, 2] - pts[:, 2].mean()) < np.ptp(pts[:, 2]) / 2 + reach)
            back = np.nonzero(near & (votes[:, column] >= 3) & (votes[:, column] >= voted * chance[:, column]))[0]
            labels[back] = o
            own = labels == o
            pts = means[own]
        x0, z0 = pts[:, 0].min() - 4 * cell - close * cell, pts[:, 2].min() - 4 * cell - close * cell
        grid = lambda q: (np.floor((q[:, 0] - x0) / cell).astype(int), np.floor((q[:, 2] - z0) / cell).astype(int))
        gx, gz = grid(pts)
        shape = (gx.max() + 5 + close, gz.max() + 5 + close)
        occupied = np.zeros(shape, bool)
        occupied[gx, gz] = True
        outline = ndimage.binary_fill_holes(ndimage.binary_closing(occupied, iterations=close))
        if outline.sum() < min_outline or 1 - occupied.sum() / outline.sum() < min_holes:
            continue
        outside = ndimage.binary_dilation(outline, iterations=int(ring / cell)) & ~outline
        near = (labels < 0) & (means[:, 1] >= top - band) & (means[:, 1] <= bottom + band)
        idx = np.nonzero(near)[0]
        ix, iz = grid(means[idx])
        inside_grid = (ix >= 0) & (iz >= 0) & (ix < shape[0]) & (iz < shape[1])
        idx, ix, iz = idx[inside_grid], ix[inside_grid], iz[inside_grid]
        ring_idx = idx[outside[ix, iz]]
        hole_idx = idx[outline[ix, iz]]
        if not len(hole_idx) or len(ring_idx) < 20:
            continue
        mine, floor = np.median(colors[own], 0), np.median(colors[ring_idx], 0)
        if np.linalg.norm(mine - floor) < 0.15:
            continue  # the same colour as the floor around it: colour cannot tell them apart
        like = lambda i: np.linalg.norm(colors[i] - mine, axis=1) < np.linalg.norm(colors[i] - floor, axis=1)
        # Inside the mat nothing else was filmed, so all of it at mat height is mat; along the
        # edge the outline may reach onto the floor, so there go by colour.
        interior = ndimage.binary_erosion(outline, iterations=edge)
        hx, hz = grid(means[hole_idx])
        deep = interior[hx, hz]
        take = np.concatenate([hole_idx[deep], hole_idx[~deep][like(hole_idx[~deep])]])
        labels[take] = o
        # SAM 3 often outlines only part of a mat. Spread from it over touching splats at its
        # height that look like it rather than the floor, up to `spread` times its size.
        box = (np.abs(means[:, 0] - pts[:, 0].mean()) < np.ptp(pts[:, 0]) / 2 + reach) & \
              (np.abs(means[:, 2] - pts[:, 2].mean()) < np.ptp(pts[:, 2]) / 2 + reach) & \
              (labels < 0) & (means[:, 1] >= top - band) & (means[:, 1] <= bottom + band)
        cand = np.nonzero(box)[0]
        cand = cand[like(cand)]
        if len(cand):
            spread_to = touching(means, np.nonzero(labels == o)[0], cand, step, int(spread * own.sum()))
            labels[spread_to] = o
            take = np.concatenate([take, spread_to])
        filled[o] = len(take)
    return labels, filled


def grow(means, scales, labels, votes, chance, min_splats, flat=None, radius=0.012, pad=0.3, max_box=0.5,
         reject_fraction=0.2, base_gap=0.004, cap=1.0):
    """Add the splats each object's surface votes missed: its back, underside and inside.

    Starting from an object's labeled splats, take connected unlabeled splats (within a
    radius scaled to the object's splat size) inside its padded box and above its base,
    nearest first, and at most cap times as many as it already has. Never take a splat
    on the room's flat surfaces (flat), nor one the views clearly showed as something
    else: visible with the object in view at least 3 times, yet inside its mask under
    reject_fraction of those times. Without these limits an object spreads along the wall
    or counter it touches and drags it along. The PLY convention is +y down.
    """
    from scipy.spatial import cKDTree
    labels = labels.copy()
    added = {}
    for o in range(votes.shape[1]):
        own = np.nonzero(labels == o)[0]
        if len(own) < min_splats:
            continue
        pts = means[own]
        lo, hi = np.percentile(pts, [2, 98], axis=0)
        size = hi - lo
        if size.max() > max_box:
            continue
        r = max(radius, 1.5 * float(np.median(scales[own])))
        # pad by the largest side on every axis: a box fit to the faces the camera saw can be
        # thin along the axis it never looked down (an object against a wall).
        blo, bhi = lo - (size.max() * pad + r), hi + (size.max() * pad + r)
        bhi[1] = hi[1] - base_gap  # never below the object's base (fill_columns handles a missing bottom)
        free = (labels < 0) & np.all((means >= blo) & (means <= bhi), 1)
        if flat is not None:
            free &= ~flat
        rejected = (chance[:, o] >= 3) & (votes[:, o] < reject_fraction * chance[:, o])
        cand = np.nonzero(free & ~rejected)[0]
        if not len(cand):
            continue
        tree = cKDTree(means[cand])
        taken = np.zeros(len(cand), bool)
        budget = int(cap * len(own))
        frontier = pts
        while len(frontier) and taken.sum() < budget:
            hits = tree.query_ball_point(frontier, r, return_sorted=False)
            new = np.unique(np.fromiter((j for h in hits for j in h), np.int64))
            new = new[~taken[new]] if len(new) else new
            if not len(new):
                break
            new = new[:budget - int(taken.sum())]
            taken[new] = True
            frontier = means[cand[new]]
        labels[cand[taken]] = o
        added[o] = int(taken.sum())
    return labels, added


def split_parts(means, labels, n, gap=0.02, min_part=300, part_share=0.25, attach=0.05, under=0.1):
    """Split objects whose splats form separate clusters, and drop detached crumbs.

    One SAM 3 track sometimes covers two neighbours (a bottle and the paper towel roll
    beside it). Clusters more than `gap` apart with at least max(min_part, part_share of
    the object) splats become objects of their own. Smaller clusters join the nearest big
    one if within `attach`, or if they lie right under or over it inside its outline
    (within `under`: a bin's lower half, a bottle's cap); otherwise they return to the
    room rather than fly along.
    Returns (labels, parent) where parent[i] is the input object of output object i.
    """
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    out = np.full_like(labels, -1)
    parent = []
    for o in range(n):
        idx = np.nonzero(labels == o)[0]
        if not len(idx):
            continue
        tree = cKDTree(means[idx])
        _, comp = connected_components(tree.sparse_distance_matrix(tree, gap, output_type='coo_matrix'), directed=False)
        sizes = np.bincount(comp)
        order = np.argsort(-sizes)
        big = [c for c in order if sizes[c] >= max(min_part, part_share * len(idx))] or [order[0]]
        trees = {c: cKDTree(means[idx[comp == c]]) for c in big}
        owner = np.where(np.isin(comp, big), comp, -1)
        for c in order:
            if c in big:
                continue
            dist = {b: trees[b].query(means[idx[comp == c]])[0].min() for b in big}
            nearest = min(dist, key=dist.get)
            if dist[nearest] < attach:
                owner[comp == c] = nearest
                continue
            # A piece right under or over a big one, inside its outline, is the rest of it.
            piece = means[idx[comp == c]]
            for b in big:
                body = means[idx[comp == b]]
                lo, hi = np.percentile(body[:, 1], [2, 98])
                below = np.median(piece[:, 1]) > np.percentile(body[:, 1], 90) and piece[:, 1].min() - hi < under
                above = np.median(piece[:, 1]) < np.percentile(body[:, 1], 10) and lo - piece[:, 1].max() < under
                inside = in_footprint(piece, footprint(body)).mean() > 0.5
                # a jug's cap sits off its body's centre; over it is enough
                over = np.all((piece[:, [0, 2]].mean(0) > body[:, [0, 2]].min(0) - 0.03)
                              & (piece[:, [0, 2]].mean(0) < body[:, [0, 2]].max(0) + 0.03))
                if (below and inside) or (above and over):
                    owner[comp == c] = b
                    break
        for c in big:
            out[idx[owner == c]] = len(parent)
            parent.append(o)
    return out, parent


def merge_stacked(means, labels, parent, names=None, touch=0.015, share=0.6, name_share=0.3, seam=0.6):
    """Merge touching pieces that are one object.

    SAM 3 sometimes outlines the top of a bottle or the front of a roll as one thing and
    the rest as another. Touching pieces merge when one lies mostly inside the other's
    floor-plan footprint, or a third of it when both got the same name and one sits above
    the other or most of the smaller one lies along the seam (two bottles in a row stand
    at the same height and touch along less than `seam` of the smaller one).
    Returns (labels, parent) renumbered.
    """
    from scipy.spatial import cKDTree
    n = len(parent)
    sizes = np.bincount(labels[labels >= 0], minlength=n)
    cells = {i: footprint(means[labels == i], dilate=0) for i in range(n) if sizes[i]}
    trees = {i: cKDTree(means[labels == i]) for i in cells}
    uf = UnionFind()
    for a in cells:
        uf.find(a)
        for b in cells:
            if b <= a:
                continue
            small, big = (a, b) if sizes[a] < sizes[b] else (b, a)
            same_name = names is not None and names[a] == names[b]
            overlap = np.isin(cells[small], cells[big]).mean()
            if overlap < share:
                # Below `share`, same-name pieces merge only when one sits on top of the
                # other (a bottle's cap and body), not side by side at the same height.
                if not same_name or overlap < name_share:
                    continue
                ys, yb = means[labels == small, 1], means[labels == big, 1]
                lo, hi = np.percentile(yb, [20, 80])
                if lo <= np.median(ys) <= hi:
                    # Side by side: two halves of one appliance share a long seam; two
                    # bottles in a row touch along less of their surface.
                    near = trees[big].query(trees[small].data, distance_upper_bound=touch)[0] < touch
                    if near.mean() < seam:
                        continue
            if trees[big].query(trees[small].data, distance_upper_bound=touch)[0].min() < touch:
                uf.union(a, b)
    groups = {}
    for i in cells:
        groups.setdefault(uf.find(i), []).append(i)
    remap = np.full(n + 1, -1, np.int32)
    new_parent = []
    for new, group in enumerate(sorted(groups.values())):
        remap[group] = new
        new_parent.append(parent[max(group, key=lambda i: sizes[i])])
    return np.where(labels >= 0, remap[labels], -1).astype(np.int32), new_parent


def name_parts(labels, parent, votes, chance, names, top=3):
    """Pick each object's detections and label from the votes of its own splats.

    The columns holding most of an object's votes are its detections; the label is the
    name with the most votes. When two pieces split from one object would get the same
    name, the second takes its next detection whose mask held it at least half the time.
    Returns (columns per object, label per object).
    """
    totals = [votes[labels == i].sum(0, dtype=np.int64) for i in range(len(parent))]
    columns, label_of, used = [None] * len(parent), [None] * len(parent), {}
    # the piece with the strongest claim on a name takes it first
    for i in sorted(range(len(parent)), key=lambda i: -totals[i].max()):
        p = parent[i]
        mask = labels == i
        total = totals[i]
        cols = [int(c) for c in np.argsort(-total)[:top] if total[c] > 0.1 * total.max()]
        counts = {}
        for c in cols:
            counts[names[c]] = counts.get(names[c], 0) + int(total[c])
        label = max(counts, key=counts.get)
        taken = used.setdefault(p, set())
        if label in taken:
            ratio = {}
            for c in cols:
                seen = chance[mask, c].sum(dtype=np.int64)
                if seen >= 50 and names[c] not in taken:
                    ratio[names[c]] = max(ratio.get(names[c], 0), total[c] / seen)
            if ratio and max(ratio.values()) >= 0.5:
                label = max(ratio, key=ratio.get)
        taken.add(label)
        columns[i] = cols
        label_of[i] = label
    return columns, label_of


def robust_box(points):
    lo, hi = np.percentile(points, [2, 98], axis=0)
    return lo, hi


def box_overlap(a, b):
    """(IoU, intersection / smaller box) of two axis-aligned boxes."""
    lo, hi = np.maximum(a[0], b[0]), np.minimum(a[1], b[1])
    inter = np.prod(np.clip(hi - lo, 0, None))
    vol = lambda box: np.prod(np.clip(box[1] - box[0], 0, None))
    return inter / max(vol(a) + vol(b) - inter, 1e-12), inter / max(min(vol(a), vol(b)), 1e-12)


# ---------------------------------------------------------------- preview

def contact_sheet(path, objects, frames, label_maps, track_lists, cell=256, columns=5):
    from PIL import Image, ImageDraw
    if not objects:
        return
    rows = (len(objects) + columns - 1) // columns
    sheet = Image.new('RGB', (columns * cell, rows * (cell + 22)), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for n, ob in enumerate(objects):
        f = ob['best_frame_index']
        mask = np.isin(label_maps[f], track_lists[ob['id']])
        img = frames[f].copy()
        img[~mask] = (img[~mask] * 0.35).astype(np.uint8)
        ys, xs = np.nonzero(mask)
        if len(xs):
            pad = 20
            x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, img.shape[1])
            y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, img.shape[0])
            img = img[y0:y1, x0:x1]
        tile = Image.fromarray(img)
        tile.thumbnail((cell, cell))
        x, y = (n % columns) * cell, (n // columns) * (cell + 22)
        sheet.paste(tile, (x + (cell - tile.width) // 2, y + (cell - tile.height) // 2))
        draw.text((x + 6, y + cell + 4), f"{ob['id']:02d} {ob['label']} ({ob['score']:.2f})", fill=(230, 230, 230))
    sheet.save(path, quality=88)


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description='Segment the objects in a portable room export.')
    p.add_argument('room', help='Output directory from room_explorer.train')
    p.add_argument('--prompts', default=DEFAULT_PROMPTS)
    p.add_argument('--work', help='Aligned work directory from training this exact scene')
    p.add_argument('--patch-surfaces', action='store_true',
                   help='Fill flat support surfaces beneath the selected objects')
    p.add_argument('--min-score', type=float, default=0.5)
    p.add_argument('--min-frames', type=int, default=3)
    p.add_argument('--min-views', type=int, default=3)
    p.add_argument('--min-fraction', type=float, default=0.5,
                   help='share of the frames with the object in view where a splat must fall inside its mask')
    p.add_argument('--save-votes', action='store_true', help='also write work/votes.npz for tuning growth')
    p.add_argument('--no-grow', action='store_true',
                   help="keep only splats seen on objects' surfaces (skip adding their backs and insides)")
    p.add_argument('--min-splats', type=int, default=100)
    p.add_argument('--min-object-frames', type=int, default=10, help='drop objects seen in fewer frames')
    p.add_argument('--min-object-score', type=float, default=0.75, help='drop objects whose best detection scored lower')
    p.add_argument('--min-object-splats', type=int, default=300, help='drop objects with fewer splats')
    p.add_argument('--depth-tol', type=float, default=0.05)
    p.add_argument('--max-area-frac', type=float, default=0.35, help='drop tracks whose mask ever covers more of the frame than this')
    p.add_argument('--contain', type=float, default=0.7, help='merge groups when box overlap / smaller box exceeds this')
    p.add_argument('--no-cache', action='store_true')
    p.add_argument('--window', type=int, default=40)
    p.add_argument('--overlap', type=int, default=8)
    p.add_argument('--precision', default='float16', choices=['float16', 'float32'])
    args = p.parse_args()

    room = Path(args.room).expanduser().resolve()
    work = Path(args.work).expanduser().resolve() if args.work else room / 'work'
    scene = room / 'scene.ply'
    metadata = work / 'camera.json'
    if not scene.is_file() or not metadata.is_file():
        p.error(f'Segmentation requires the trained scene at {scene} and its aligned views at {metadata}.')
    try:
        require_cuda()
    except ValueError as error:
        p.error(str(error))
    out = room / 'objects'
    training = work / json.loads(metadata.read_text(encoding='utf-8'))['training']
    prompts = [t.strip() for t in args.prompts.split(',') if t.strip()]
    frames, viewmats, Ks, _, _ = load_dataset(training)
    log(f'Segmenting {len(frames)} frames with {len(prompts)} prompts')

    t0 = time.time()
    cache = work / 'sam3_cache.pkl'
    key = {'prompts': prompts, 'precision': args.precision, 'window': args.window,
           'overlap': args.overlap, 'n': len(frames)}
    loaded = None
    if cache.exists() and not args.no_cache:
        saved = pickle.loads(cache.read_bytes())
        if saved['key'] == key:
            loaded = saved['data']
            log('Reusing cached SAM 3 results (use --no-cache to redo)')
    if loaded is None:
        try:
            loaded = run_sam3(frames, prompts, args.precision, args.window, args.overlap)
        except FloatingPointError:
            if args.precision == 'float32':
                raise
            log('float16 gave invalid scores; rerunning SAM 3 in float32')
            loaded = run_sam3(frames, prompts, 'float32', args.window, args.overlap)
        cache.write_bytes(pickle.dumps({'key': key, 'data': loaded}))
    label_maps, tracks, pair_iou = loaded
    log(f'SAM 3 found {len(tracks)} tracks in {(time.time() - t0) / 60:.1f} min')

    # Keep confident, persistent tracks; merge tracks that are the same object in 2D.
    frame_px = label_maps[0].size
    too_big = {t for t, info in tracks.items() if info.get('max_area', info['best_area']) > args.max_area_frac * frame_px}
    keep = {t for t, info in tracks.items() if info['score'] >= args.min_score and info['frames'] >= args.min_frames
            and t not in too_big}
    log(f'Dropped {len(too_big)} tracks covering >{args.max_area_frac:.0%} of the frame')
    uf = UnionFind()
    for t in keep:
        uf.find(t)
    for a, b in pair_iou:
        if a in keep and b in keep:
            uf.union(a, b)
    groups: dict[int, list[int]] = {}
    for t in keep:
        groups.setdefault(uf.find(t), []).append(t)
    group_list = list(groups.values())
    track_index = {t: g for g, members in enumerate(group_list) for t in members}

    rows = read_ply(scene)
    gs = splat_params(rows)
    t1 = time.time()
    k = max(len(group_list), 1)
    votes, chance = vote(gs[0], gs, viewmats, Ks, label_maps, track_index, k, args.depth_tol)
    labels = assign(votes, chance, args.min_views, args.min_fraction)
    log(f'Voting done in {(time.time() - t1):.0f} s')

    # Merge same-prompt groups that occupy the same 3D box (track lost and re-found).
    means = gs[0]
    boxes = {g: robust_box(means[labels == g]) for g in range(len(group_list)) if (labels == g).sum() >= args.min_splats}
    uf3 = UnionFind()
    names = {g: {tracks[t]['prompt'] for t in group_list[g]} for g in boxes}
    gids = sorted(boxes)
    for i, a in enumerate(gids):
        uf3.find(a)
        for b in gids[i + 1:]:
            iou3, inside = box_overlap(boxes[a], boxes[b])
            if names[a] & names[b] and (iou3 > 0.5 or inside > args.contain):
                uf3.union(a, b)
    merged_tracks = {}
    for group in gids:
        merged_tracks.setdefault(uf3.find(group), []).extend(group_list[group])
    roots = sorted(merged_tracks)
    object_ids = {root: index for index, root in enumerate(roots)}
    remap = np.full(len(group_list) + 1, -1, np.int32)
    for group in gids:
        remap[group] = object_ids[uf3.find(group)]
    labels = np.where(labels >= 0, remap[labels], -1).astype(np.int32)

    if roots:
        votes = merge_columns(votes, remap, len(roots))
        chance = merge_columns(chance, remap, len(roots))
        if args.save_votes:
            # Per-object vote tables for the splats that were ever judged, so growth can be
            # tuned offline (python -m room_explorer.segment_grow) without rerunning voting.
            seen = np.nonzero(chance.any(1))[0]
            np.savez_compressed(work / 'votes.npz', index=seen.astype(np.int32),
                                votes=votes[seen].astype(np.int16), chance=chance[seen].astype(np.int16),
                                labels=labels)
            log(f'Saved vote tables for {len(seen):,} splats to {work / "votes.npz"}')
    chosen = {}  # object index -> label picked from its splats' votes
    primary = None  # object index -> tracks of its main detection
    if not args.no_grow and roots:
        t2 = time.time()
        scales = np.exp(gs[1]).max(1)
        colors = np.clip(0.5 + 0.2821 * np.stack([rows[f'f_dc_{i}'] for i in range(3)], 1), 0, 1)
        names = []
        for root in roots:
            best_track = max(merged_tracks[root], key=lambda track: tracks[track]['score'])
            names.append(tracks[best_track]['prompt'])
        claimed = labels.copy()  # -1 indexes the trailing False in fill_columns
        labels, dropped = dissolve_blobs(means, labels)
        if dropped:
            log(f'Returned {len(dropped)} objects wider than 0.6 units to the room: {dropped}')
        flat, strict = flat_surface(means, find_planes(means[labels < 0]))
        labels = strip_surface(means, colors, labels, flat)
        floor = floor_level(means, flat)
        filled = {}
        for _ in range(4):  # an object's outline grows as it takes back its pieces; look again
            labels, more = fill_columns(means, labels, flat, strict, len(roots), args.min_splats,
                                        claimed=claimed, names=names, votes=votes, chance=chance, floor=floor)
            for g, count in more.items():
                filled[g] = filled.get(g, 0) + count
            if not sum(more.values()):
                break
        labels, added = grow(means, scales, labels, votes, chance, args.min_splats, flat=flat)
        labels, voted = claim_voted(means, labels, len(roots), strict, votes, chance, names)
        added = {g: added.get(g, 0) + voted.get(g, 0) for g in set(added) | set(voted)}
        added = {g: added.get(g, 0) + filled.get(g, 0) for g in set(added) | set(filled)}
        log(f'Grew objects in {time.time() - t2:.0f} s ({flat.mean():.0%} of splats on flat room surfaces): '
            + ', '.join(f'{g}: +{n}' for g, n in sorted(added.items())))
        groups = merge_touching(means, labels, len(roots), args.min_splats)
        remap = np.full(len(roots) + 1, -1, np.int32)
        for new, group in enumerate(groups):
            remap[group] = new
        labels = np.where(labels >= 0, remap[labels], -1).astype(np.int32)
        labels, parent = split_parts(means, labels, len(groups))
        _, first_names = name_parts(labels, parent, votes, chance, names)
        labels, parent = merge_stacked(means, labels, parent, first_names)
        columns, part_names = name_parts(labels, parent, votes, chance, names)
        if floor is not None:
            # Splitting can strand the lower half of a bin standing on the floor; fill the
            # final pieces down to the floor again.
            labels, _ = fill_columns(means, labels, flat, strict, len(parent), args.min_splats, floor=floor)
        labels, unseen = drop_unseen(labels, part_names, names, votes, chance)
        if any(unseen.values()):
            log('Returned splats no view put in their object: ' + ', '.join(f'{part_names[g]}: -{n}' for g, n in sorted(unseen.items()) if n))
        labels, trimmed = trim_planes(means, labels, part_names, columns, strict, votes, chance, names)
        log('Returned splats lying on a plane: ' + ', '.join(f'{part_names[g]}: -{n}' for g, n in sorted(trimmed.items()) if n))
        labels, tails = trim_tail(means, labels, len(part_names))
        log('Returned far tails: ' + ', '.join(f'{part_names[g]}: -{n}' for g, n in sorted(tails.items()) if n))
        labels, inside = fill_inside(means, labels, part_names, columns, flat, strict, votes, chance, names,
                                     floor=floor)
        log('Filled holes: ' + ', '.join(f'{part_names[g]}: +{n}' for g, n in sorted(inside.items()) if n))
        labels, patched = fill_flat_holes(means, colors, labels, len(parent), votes, chance)
        if patched:
            log('Filled the holes in flat objects: ' + ', '.join(f'{part_names[g]}: +{n}' for g, n in sorted(patched.items())))
        solid = solidify_floor_objects(means, rows['opacity'], labels, part_names, floor)
        if solid:
            log('Made floor mats solid: ' + ', '.join(f'{part_names[g]}: {n} splats' for g, n in sorted(solid.items()) if n))
        primary = {i: list(merged_tracks[roots[cols[0]]]) for i, cols in enumerate(columns)}
        merged_tracks = {i: [t for c in cols for t in merged_tracks[roots[c]]] for i, cols in enumerate(columns)}
        chosen = dict(enumerate(part_names))
        roots = list(range(len(parent)))
        log(f'{len(groups)} objects after merging pieces of the same thing, {len(roots)} after splitting separate ones')
    del votes, chance

    # Drop objects SAM 3 barely saw: a few-frame, low-score detection is usually a piece of
    # the sink or counter, and dragging it moves a smear.
    kept = []
    for root in roots:
        members = primary[root] if primary is not None else merged_tracks[root]
        frames_seen = sum(tracks[t]['frames'] for t in members)
        score = max(tracks[t]['score'] for t in members)
        count = int((labels == roots.index(root)).sum())
        if frames_seen >= args.min_object_frames and score >= args.min_object_score and count >= args.min_object_splats:
            kept.append(root)
        else:
            log(f'Dropped {chosen.get(roots.index(root), tracks[members[0]]["prompt"])}: '
                f'{frames_seen} frames, score {score:.2f}, {count} splats')
    remap = np.full(len(roots) + 1, -1, np.int32)
    for new, root in enumerate(kept):
        remap[roots.index(root)] = new
    labels = np.where(labels >= 0, remap[labels], -1).astype(np.int32)
    chosen = {new: chosen[roots.index(root)] for new, root in enumerate(kept) if roots.index(root) in chosen}
    roots = kept

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temporary:
        export = Path(temporary)
        objects, track_lists = [], {}
        for index, root in enumerate(roots):
            members = merged_tracks[root]
            mask = labels == index
            points = means[mask]
            lo, hi = robust_box(points)
            best = max(members, key=lambda track: tracks[track]['best_area'])
            prompt_scores = {}
            for track in members:
                prompt = tracks[track]['prompt']
                prompt_scores[prompt] = max(prompt_scores.get(prompt, 0), tracks[track]['score'])
            label = chosen.get(index) or max(prompt_scores, key=prompt_scores.get)
            slug = re.sub(r'[^a-z0-9]+', '_', label.lower()).strip('_')
            filename = f'object_{index:02d}_{slug}.ply'
            write_ply(export / filename, rows[mask])
            track_lists[index] = members
            objects.append({
                'id': index, 'label': label, 'prompts': sorted(prompt_scores), 'score': round(prompt_scores[label], 3),
                'splats': len(points), 'center': [round(float(x), 4) for x in points.mean(0)],
                'box_min': [round(float(x), 4) for x in lo], 'box_max': [round(float(x), 4) for x in hi],
                'frames_seen': int(sum(tracks[t]['frames'] for t in members)),
                'best_frame_index': int(tracks[best]['best_frame']), 'ply': filename, 'sam3_track_ids': members,
            })

        np.save(export / 'labels.npy', labels)
        background = rows[labels < 0]
        write_ply(export / OBJECT_BACKGROUND, background)
        if args.patch_surfaces and objects:
            parts = [(obj['ply'], rows[labels == obj['id']]) for obj in objects]
            filled, report = fill_objects(background, parts)
            write_ply(export / OBJECT_BACKGROUND_FILLED, filled)
            for name, info, error in report:
                log(f'{name}: {error}' if error else f"{name}: {info['hole_cells']} patch splats")
        manifest = export / 'objects.json'
        manifest.write_text(json.dumps({
            'scene': scene.name, 'units': 'scene units (camera path ~3 units; not meters)',
            'prompts': prompts, 'settings': {k: v for k, v in vars(args).items() if k not in {'prompts', 'room'}},
            'objects': objects,
        }, indent=1), encoding='utf-8')
        contact_sheet(export / 'preview.jpg', objects, frames, label_maps, track_lists)

        # Publish the manifest after its new assets. Keep unrelated files in the output folder.
        for path in export.iterdir():
            if path != manifest:
                path.replace(out / path.name)
        if not (args.patch_surfaces and objects):
            (out / OBJECT_BACKGROUND_FILLED).unlink(missing_ok=True)
        manifest.replace(out / manifest.name)
        if not objects:
            (out / 'preview.jpg').unlink(missing_ok=True)
        filenames = {obj['ply'] for obj in objects}
        for path in out.glob('object_*.ply'):
            if path.is_file() and re.fullmatch(r'object_\d+_[a-z0-9_]*\.ply', path.name) and path.name not in filenames:
                path.unlink()
    labeled = int((labels >= 0).sum())
    log(f'DONE {len(objects)} objects, {labeled:,} of {len(rows):,} splats labeled '
        f'({(time.time() - t0) / 60:.1f} min total)')


if __name__ == '__main__':
    main()
