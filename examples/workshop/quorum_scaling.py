"""How does a fixed free-vote quorum behave as witnesses are added, and do scaled quorums fix it?

For every TUM anchor the frozen view selector returns six witnesses, ordered by time
offset. This script records, per probe and witness, whether that witness casts a free
vote (clean 3 x 3 neighborhood, residual > 15 mm) and whether it would veto under the
frozen clean gate, the center gate, or the 3 x 3 neighborhood gate. Rules are then
evaluated on the first n witnesses, n = 1..6, so every budget sees the same probes.

Rules compared (all at the frozen 15 mm cutoff):
  fixed q=2         free if >= 2 free votes and no veto
  majority          q = ceil(n / 2)
  unanimity         q = n
  signed count      free if (free votes - surface hits) >= 1, no hard veto (Merrell-style)

An independent-witness model predicts the fixed-quorum curve from per-witness rates:
P(free) = (1 - h)^n * P(Binomial(n, v) >= q), with h the per-witness veto rate and v the
free-vote rate among non-vetoing witnesses.

PYTHONPATH=. python examples/workshop/quorum_scaling.py --tum $TUM/rgbd_dataset_freiburg1_desk \
  $TUM/rgbd_dataset_freiburg2_desk $TUM/rgbd_dataset_freiburg3_cabinet \
  $TUM/rgbd_dataset_freiburg3_long_office_household --out examples/workshop/quorum_scaling
(reuses quorum_scaling_anchor_counts.csv.gz if it exists)
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from depth_observability import OFFSETS_MM, TOL, anchor_queries  # noqa: E402
from edge_side_audit import edge_side, reference_stencil  # noqa: E402
from patch_observability import tum_frames  # noqa: E402
from room_explorer.support_ray_pilot import depth  # noqa: E402
from veto_gate_ablation import lookup  # noqa: E402

DEV = {'freiburg1_desk'}
CUTOFF = .015
W = 6
GATES = ('clean', 'center', 'neighbor')


POLICIES = [('fixed2', g) for g in GATES] + [('majority', 'clean'), ('majority', 'neighbor'),
                                              ('unanimity', 'clean'), ('signed', 'center'), ('signed', 'neighbor')]


def decide(b, n, rule, gate):
    votes = b['vote'][:n].sum(axis=0)
    hits = b[gate][:n].sum(axis=0)
    if rule == 'signed':
        return votes - hits >= 1
    q = {'fixed2': 2, 'majority': math.ceil(n / 2), 'unanimity': n}[rule]
    return (votes >= q) & (hits == 0)


def collect(root, refs):
    """Per-anchor counts of free decisions for every policy and budget, plus per-witness marginals."""
    scene = root.name.removeprefix('rgbd_dataset_')
    rows = []
    for anchor_id, anchor, d_ref, k, witnesses, _, _ in tum_frames(root, refs):
        points, edge = anchor_queries(d_ref, anchor, k)
        _, _, patch = reference_stencil(d_ref)
        side = np.where(edge, edge_side(patch, 15), 'interior')
        region = np.where(side == 'interior', 'interior', 'boundary')
        looks = [lookup(points, w, depth(w), k) for w in witnesses[:W]]
        n_q = len(edge)
        r = np.stack([x[0] for x in looks]).reshape(W, len(OFFSETS_MM), n_q)
        clean = np.stack([x[1] for x in looks]).reshape(W, len(OFFSETS_MM), n_q)
        near = np.stack([x[2] for x in looks], axis=1).reshape(9, W, len(OFFSETS_MM), n_q).any(axis=0)
        valid = np.isfinite(r)
        rr = np.nan_to_num(r, nan=1.)
        for oi, offset in enumerate(OFFSETS_MM):
            if offset == 10:
                continue
            target = 'surface' if offset == 0 else 'offset'
            b = dict(vote=clean[:, oi] & (r[:, oi] > CUTOFF), clean=clean[:, oi] & (np.abs(rr[:, oi]) <= TOL),
                     center=valid[:, oi] & (np.abs(rr[:, oi]) <= TOL), neighbor=near[:, oi])
            for reg in ('boundary', 'interior'):
                m = region == reg
                if not m.any():
                    continue
                bm = {key: v[:, m] for key, v in b.items()}
                base = dict(scene=scene, anchor=anchor_id, region=reg, target=target, queries=int(m.sum()))
                for gate in GATES:
                    rows.append(dict(base, rule='marginal', gate=gate, n=0, free=0,
                                     hit_obs=int(bm[gate].sum()), vote_nohit=int((bm['vote'] & ~bm[gate]).sum()),
                                     nohit_obs=int((~bm[gate]).sum())))
                for rule, gate in POLICIES:
                    for n in range(1, W + 1):
                        rows.append(dict(base, rule=rule, gate=gate, n=n, free=int(decide(bm, n, rule, gate).sum())))
    return pd.DataFrame(rows)


def predicted(m, n, q=2):
    h = m.hit_obs / (m.queries * W)
    v = m.vote_nohit / m.nohit_obs
    tail = sum(math.comb(n, j) * v ** j * (1 - v) ** (n - j) for j in range(q, n + 1))
    return 100 * (1 - h) ** n * tail


def summarize(df):
    key = ['scene', 'region', 'target', 'rule', 'gate', 'n']
    per = df[df.rule != 'marginal'].groupby(key, as_index=False)[['queries', 'free']].sum()
    per['rate'] = 100 * per.free / per.queries
    marg = df[df.rule == 'marginal'].groupby(['scene', 'region', 'target', 'gate'])[
        ['queries', 'hit_obs', 'vote_nohit', 'nohit_obs']].sum()
    per['predicted'] = [predicted(marg.loc[(s, r, t, g)], n) if rule == 'fixed2' else np.nan
                        for s, r, t, g, n, rule in zip(per.scene, per.region, per.target, per.gate, per.n, per.rule)]
    per['split'] = np.where(per.scene.isin(DEV), 'development', 'evaluation')
    mean = per.groupby(['split', 'region', 'target', 'rule', 'gate', 'n'])[['rate', 'predicted']].mean()
    return per, mean.reset_index()


def bootstrap(df, draws=2000, seed=0):
    """Paired anchor resamples, fixed q=2: rate at n=4 or 6 minus n=2, evaluation split, equal recording weight."""
    rng = np.random.default_rng(seed)
    ev = df[~df.scene.isin(DEV) & (df.rule == 'fixed2')]
    rows = []
    for region in ('boundary', 'interior'):
        for target in ('surface', 'offset'):
            x = ev[(ev.region == region) & (ev.target == target)]
            data = {}
            for scene, y in x.groupby('scene'):
                t = y.pivot_table(index='anchor', columns=['gate', 'n'], values='free', aggfunc='sum')
                q = y[(y.gate == 'clean') & (y.n == 2)].groupby('anchor').queries.sum().reindex(t.index)
                data[scene] = (t, q.to_numpy())
            draws_idx = [{s: rng.integers(0, len(t), len(t)) for s, (t, _) in data.items()} for _ in range(draws)]
            for g in GATES:
                for n_hi in (4, 6):
                    def value(sel):
                        return np.mean([100 * (t[(g, n_hi)].to_numpy()[i].sum() - t[(g, 2)].to_numpy()[i].sum())
                                        / q[i].sum() for s, (t, q) in data.items() for i in [sel[s]]])
                    est = value({s: np.arange(len(t)) for s, (t, _) in data.items()})
                    dist = [value(d) for d in draws_idx]
                    rows.append(dict(region=region, target=target, gate=g, contrast=f'n={n_hi} minus n=2',
                                     delta_pp=est, lo_pp=np.percentile(dist, 2.5), hi_pp=np.percentile(dist, 97.5)))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tum', nargs='+', type=Path, required=True)
    p.add_argument('--refs', type=int, default=64)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    counts = Path(f'{args.out}_anchor_counts.csv.gz')
    if counts.exists():
        df = pd.read_csv(counts)
    else:
        df = pd.concat([collect(root, args.refs) for root in args.tum], ignore_index=True)
        df.to_csv(counts, index=False)
    per, mean = summarize(df)
    mean.to_csv(f'{args.out}_rates.csv', index=False)
    bootstrap(df).to_csv(f'{args.out}_contrasts.csv', index=False)


if __name__ == '__main__':
    main()
