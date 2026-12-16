"""Draw the main-paper figures from checked-in aggregate tables.

python paper/make_figures.py   (from the repository root; writes paper/fig_*.svg)
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

W = Path(__file__).resolve().parents[1] / 'examples' / 'workshop'
OUT = Path(__file__).resolve().parent
NAMES = {'freiburg2_desk': 'Freiburg 2 desk', 'freiburg3_cabinet': 'Freiburg 3 cabinet',
         'freiburg3_long_office_household': 'Freiburg 3 office',
         'graspnet_0017': 'GraspNet 0017', 'graspnet_0114': 'GraspNet 0114'}
ORANGE, BLUE, GREEN, PURPLE, GRAY = '#D55E00', '#0072B2', '#009E73', '#A45283', '#5F6B7A'
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'svg.fonttype': 'none'})


def capture(scene):
    return scene.replace('_kinect', '').replace('_realsense', '')


def figure_transitions():
    pairs = pd.read_csv(W / 'budget_pair_rates.csv')
    pairs['capture'] = pairs.scene.map(capture)
    surf = pairs[pairs.target == 'surface']
    # Equal-capture transition rates for the first pair, as in paper_checks.py.
    first = surf[surf.pair == '0,1'].groupby(['capture', 'region'])[['promoted_rate', 'reversed_rate']].mean()
    trans = 100 * first.groupby('region').mean()
    veto = pd.read_csv(W / 'asymmetric_veto_rates.csv').set_index(['capture', 'region', 'target'])
    bnd = surf[surf.region == 'boundary'].groupby(['capture', 'pair'])[['two_free_rate', 'four_free_rate']].mean()

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.3), width_ratios=[1, 1.35], layout='constrained')
    y = {'Boundary': 1, 'Interior': 0}
    for label, yy in y.items():
        r = trans.loc[label.lower()]
        a.barh(yy + .18, r.promoted_rate, .34, color=ORANGE, label='New free call' if yy else None)
        a.barh(yy - .18, r.reversed_rate, .34, color=BLUE, label='Cancelled free call' if yy else None)
    a.set(yticks=[0, 1], yticklabels=['Interior', 'Boundary'], xlabel='Surface probes (%)', xlim=(0, 8),
          title='A. Transitions, 2 of 2 → 2 of 4')
    a.grid(axis='x', alpha=.2)

    order = list(NAMES)
    for i, cap in enumerate(order):
        yy = len(order) - 1 - i
        d = bnd.loc[cap]
        b.plot([100 * d.two_free_rate.min(), 100 * d.two_free_rate.max()], [yy, yy], c=GRAY, lw=2,
               label='Range of six pairs, 2 of 2' if i == 0 else None)
        b.scatter(100 * d.loc['0,1', 'two_free_rate'], yy, c=BLUE, s=18, zorder=3,
                  label='First pair, 2 of 2' if i == 0 else None)
        b.scatter(100 * d.four_free_rate.iloc[0], yy, c=ORANGE, marker='D', s=22, zorder=3,
                  label='2 of 4, clean-hit veto' if i == 0 else None)
        b.scatter(veto.loc[(cap, 'boundary', 'surface'), 'center_four_free_pct'], yy, facecolor='white',
                  edgecolor=ORANGE, marker='D', s=22, zorder=4, label='2 of 4, any-center-hit veto' if i == 0 else None)
    b.set(yticks=range(len(order)), yticklabels=[NAMES[c] for c in reversed(order)], xlim=(0, 20),
          xlabel='Boundary reference disagreement (%)', title='B. All two-view choices')
    b.grid(axis='x', alpha=.2)
    handles = [h for ax in (a, b) for h in ax.get_legend_handles_labels()[0]]
    labels = [l for ax in (a, b) for l in ax.get_legend_handles_labels()[1]]
    fig.legend(handles, labels, frameon=False, ncol=3, fontsize=7.5, loc='outside upper center')
    fig.savefig(OUT / 'fig_transitions.svg')


def figure_tradeoff():
    rates = pd.read_csv(W / 'vote_tradeoff_rates.csv').query('cutoff_mm <= 60')
    gate = pd.read_csv(W / 'veto_gate_rates.csv').query("split == 'evaluation' and region == 'boundary'")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.75), layout='constrained', sharey=True)
    styles = {(2, 2): (BLUE, 'o'), (4, 2): (ORANGE, 's'), (4, 3): (GREEN, '^'), (4, 4): (PURPLE, 'D')}
    for (views, votes), (color, marker) in styles.items():
        d = rates.query('views == @views and votes == @votes').sort_values('cutoff_mm')
        a.plot(100 * d.disagreement, 100 * d.detection, c=color, marker=marker, ms=3, lw=1.4,
               label=f'{votes} of {views} views')
        c = d[d.cutoff_mm == 15]
        a.scatter(100 * c.disagreement, 100 * c.detection, c=color, marker=marker, s=50,
                  edgecolor='white', linewidth=.7, zorder=4)
        rule = f'{votes}of{views}'
        for g, ls, fill in (('clean', ':', True), ('neighbor', '-', False)):
            d = gate.query('gate == @g and rule == @rule').sort_values('cutoff_mm')
            b.plot(d.disagreement, d.detection, c=color, ls=ls, lw=1.3 if g == 'neighbor' else 1.0,
                   marker=marker, ms=2.5, alpha=1 if g == 'neighbor' else .55)
            c = d[d.cutoff_mm == 15]
            b.scatter(c.disagreement, c.detection, marker=marker, s=50, zorder=4,
                      facecolor=color if fill else 'white', edgecolor=color, linewidth=1)
    m = rates.query('views == 4 and votes == 2 and cutoff_mm == 40')
    a.scatter(100 * m.disagreement, 100 * m.detection, facecolor='none', edgecolor=ORANGE, marker='s', s=80, zorder=5)
    a.annotate('2 of 4, 40 mm', (100 * m.disagreement.iloc[0], 100 * m.detection.iloc[0]),
               xytext=(12, -12), textcoords='offset points', fontsize=7.5, color=ORANGE)
    a.set(xlim=(0, 14), ylim=(0, 52), xlabel='Boundary surface reference disagreement (%)',
          ylabel='Boundary offset detection (%)', title='A. Vote count and cutoff, five captures')
    b.set(xlim=(0, 14), xlabel='Boundary surface reference disagreement (%)',
          title='B. Veto gate, three TUM captures')
    b.plot([], [], c=GRAY, ls=':', label='frozen clean-hit veto')
    b.plot([], [], c=GRAY, ls='-', label='neighborhood veto')
    b.legend(frameon=False, loc='lower right', fontsize=7.5)
    for ax in (a, b):
        ax.grid(alpha=.18)
    fig.legend(*a.get_legend_handles_labels(), frameon=False, ncol=4, loc='outside upper center')
    fig.savefig(OUT / 'fig_tradeoff.svg')


def figure_views():
    r = pd.read_csv(W / 'quorum_scaling_rates.csv')
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), layout='constrained')
    ev = r[(r.split == 'evaluation') & (r.region == 'boundary')]
    dv = r[(r.split == 'development') & (r.region == 'boundary')]
    for gate, color, label in (('clean', ORANGE, 'smoothness-gated veto (original)'), ('center', GRAY, 'any center hit vetoes'),
                               ('neighbor', BLUE, 'any 3×3 neighbor hit vetoes')):
        d = ev[(ev.rule == 'fixed2') & (ev.gate == gate) & (ev.target == 'surface') & (ev.n >= 2)].sort_values('n')
        a.plot(d.n, d.rate, c=color, marker='o', ms=3.5, lw=1.6, label=label)
        if gate != 'center':
            a.plot(d.n, d.predicted, c=color, ls='--', lw=1, alpha=.8)
            e = dv[(dv.rule == 'fixed2') & (dv.gate == gate) & (dv.target == 'surface') & (dv.n >= 2)].sort_values('n')
            a.plot(e.n, e.rate, c=color, ls=':', lw=1, alpha=.8)
    a.plot([], [], c=GRAY, ls='--', lw=1, label='independent-witness model')
    a.plot([], [], c=GRAY, ls=':', lw=1, label='development recording')
    a.set(xlabel='Witness views n (quorum fixed at 2)', ylabel='Boundary disagreement (%)', ylim=(0, 24),
          xticks=range(2, 7), title='A. Adding views under a fixed quorum')
    a.legend(frameon=False, fontsize=6.6, loc='upper left', ncol=2, columnspacing=0.8, handlelength=1.6)
    pols = [('fixed2', 'clean', ORANGE, 'o', '-', 'q = 2, gated veto'),
            ('fixed2', 'neighbor', BLUE, 'o', '-', 'q = 2, neighbor veto'),
            ('majority', 'clean', ORANGE, 's', ':', 'majority q, gated veto'),
            ('majority', 'neighbor', BLUE, 's', ':', 'majority q, neighbor veto'),
            ('unanimity', 'clean', PURPLE, 'D', '-', 'q = n, gated veto'),
            ('signed', 'center', GREEN, '^', '-', 'votes − hits ≥ 1 (Merrell-style)')]
    for rule, gate, color, marker, ls, label in pols:
        d = ev[(ev.rule == rule) & (ev.gate == gate) & (ev.n >= 2)].pivot_table(index='n', columns='target', values='rate')
        b.plot(d.surface, d.offset, c=color, ls=ls, marker=marker, ms=3, lw=1.1, label=label)
        b.scatter(d.surface.iloc[-1], d.offset.iloc[-1], c=color, marker=marker, s=40, edgecolor='white', zorder=4)
    b.set(xlabel='Boundary disagreement (%)', ylabel='Boundary detection (%)', xlim=(0, 30), ylim=(0, 80),
          title='B. Other vote rules, n = 2–6')
    b.legend(frameon=False, fontsize=6.6, loc='lower right')
    for ax in (a, b):
        ax.grid(alpha=.18)
    fig.savefig(OUT / 'fig_views.svg')


if __name__ == '__main__':
    figure_transitions()
    figure_tradeoff()
    figure_views()
