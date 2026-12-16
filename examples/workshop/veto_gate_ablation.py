"""Does the witness cleanliness gate discard veto evidence at depth edges?

The frozen rule requires a clean 3 x 3 witness neighborhood both to vote free and
to veto. This ablation keeps the free-vote gate unchanged and relaxes only the
veto, so it can be compared with the frozen counts on identical probes:

  clean     frozen rule: a clean center return within 15 mm vetoes
  center    any valid center return within 15 mm vetoes, clean or not
  neighbor  any valid return in the 3 x 3 lookup neighborhood within 15 mm vetoes

Free votes always need a clean neighborhood and a residual above the cutoff.
Writes per-anchor counts so paired anchor resamples can be drawn later.

PYTHONPATH=. python examples/workshop/veto_gate_ablation.py \
  --tum $TUM/rgbd_dataset_freiburg2_desk $TUM/rgbd_dataset_freiburg3_cabinet \
        $TUM/rgbd_dataset_freiburg3_long_office_household \
  --check examples/workshop/budget_pair_rates.csv --out /tmp/veto_gate_counts.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_observability import OFFSETS_MM, TOL, anchor_queries  # noqa: E402
from edge_side_audit import edge_side, reference_stencil  # noqa: E402
from patch_observability import tum_frames  # noqa: E402
from room_explorer.support_ray_pilot import depth, observe  # noqa: E402

GATES = ('clean', 'center', 'neighbor')
CUTOFFS_MM = (15, 20, 25, 30, 40, 50, 60)
RULES = (('2of2', 2, 2), ('2of4', 4, 2), ('3of4', 4, 3), ('4of4', 4, 4))


def lookup(points, pose, d, k):
    """Frozen observer plus the raw 3 x 3 neighborhood residuals of the same lookup."""
    r, clean = observe(points, pose, depth_image=d, intrinsics=k)
    fx, fy, cx, cy = k
    p = (points - pose[2]) @ pose[3]
    z = p[:, 2]
    u = np.rint(fx * p[:, 0] / np.maximum(z, 1e-6) + cx).astype(int)
    v = np.rint(fy * p[:, 1] / np.maximum(z, 1e-6) + cy).astype(int)
    inside = (u > 0) & (u < d.shape[1] - 1) & (v > 0) & (v < d.shape[0] - 1) & (z > 0)
    uc, vc = np.clip(u, 1, d.shape[1] - 2), np.clip(v, 1, d.shape[0] - 2)
    patch = np.stack([d[vc+dv, uc+du] for dv in (-1, 0, 1) for du in (-1, 0, 1)])
    near = (patch > 0) & (np.abs(patch - z) <= TOL)
    return r, clean, inside[None] & near


def decide(r, clean, near, gate, views, quorum, cutoff):
    r, clean, near = r[:views], clean[:views], near[:, :views]
    valid = np.isfinite(r)
    free_votes = (clean & (r > cutoff)).sum(axis=0)
    if gate == 'clean':
        hit = clean & (np.abs(r) <= TOL)
    elif gate == 'center':
        hit = valid & (np.abs(np.nan_to_num(r, nan=1.)) <= TOL)
    else:
        hit = near.any(axis=0)
    return (free_votes >= quorum) & ~hit.any(axis=0)


def run(root, refs):
    scene = root.name.removeprefix('rgbd_dataset_')
    rows = []
    for anchor_id, anchor, d_ref, k, witnesses, _, _ in tum_frames(root, refs):
        points, edge = anchor_queries(d_ref, anchor, k)
        _, _, patch = reference_stencil(d_ref)
        assert patch.shape[1] == len(edge)
        side = np.where(edge, edge_side(patch, 15), 'interior')
        stratum = np.where(side == 'ambiguous', 'ambiguous', np.where(side == 'interior', 'interior', 'extrema_near'))
        looks = [lookup(points, w, depth(w), k) for w in witnesses[:4]]
        n = len(edge)
        r = np.stack([x[0] for x in looks]).reshape(4, len(OFFSETS_MM), n)
        clean = np.stack([x[1] for x in looks]).reshape(4, len(OFFSETS_MM), n)
        near = np.stack([x[2] for x in looks], axis=1).reshape(9, 4, len(OFFSETS_MM), n)
        for oi, offset in enumerate(OFFSETS_MM):
            if offset == 10:
                continue
            target = 'surface' if offset == 0 else 'offset_20_to_60mm'
            for gate in GATES:
                for name, views, quorum in RULES:
                    for cutoff in CUTOFFS_MM:
                        free = decide(r[:, oi], clean[:, oi], near[:, :, oi], gate, views, quorum, cutoff / 1000)
                        for s in ('interior', 'ambiguous', 'extrema_near'):
                            mask = stratum == s
                            rows.append(dict(scene=scene, anchor=anchor_id, stratum=s, target=target, gate=gate,
                                             rule=name, cutoff_mm=cutoff, queries=int(mask.sum()),
                                             free=int((free & mask).sum())))
    df = pd.DataFrame(rows)
    return df.groupby(['scene', 'anchor', 'stratum', 'target', 'gate', 'rule', 'cutoff_mm'], as_index=False).sum()


def check_frozen(df, path):
    """The frozen gate must reproduce the published first-pair counts exactly."""
    ref = pd.read_csv(path).query("pair == '0,1'")
    x = df.query("gate == 'clean' and cutoff_mm == 15").copy()
    x['region'] = np.where(x.stratum == 'interior', 'interior', 'boundary')
    got = x.groupby(['scene', 'region', 'target', 'rule'])[['queries', 'free']].sum()
    names = {'2of2': 'two_free', '2of4': 'four_free', '3of4': 'three_of_four', '4of4': 'all_four'}
    checked = 0
    for _, row in ref.iterrows():
        key = (row.scene, row.region, row.target)
        if (*key, '2of2') not in got.index:
            continue
        for rule, column in names.items():
            g = got.loc[(*key, rule)]
            assert g.queries == row.queries and g.free == row[column], (key, rule, g.to_dict(), row[column])
            checked += 1
    assert checked, 'no overlapping captures to check'
    print(f'Frozen gate reproduces {checked} published counts exactly', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tum', nargs='+', type=Path, required=True)
    p.add_argument('--refs', type=int, default=64)
    p.add_argument('--check', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    df = pd.concat([run(root, args.refs) for root in args.tum], ignore_index=True)
    if args.check:
        check_frozen(df, args.check)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)


if __name__ == '__main__':
    main()
