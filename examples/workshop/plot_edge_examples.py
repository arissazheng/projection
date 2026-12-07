"""Render selected TUM witness neighborhoods locally; do not redistribute sensor patches."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from room_explorer.support_ray_pilot import depth, inputs

LABELS = {'foreground_promoted': 'Foreground promotion',
          'background_promoted': 'Background promotion',
          'foreground_reversed': 'Foreground cancellation'}


def draw(rows, tum):
    pairs = inputs(tum)
    fig, axes = plt.subplots(len(LABELS), 5, figsize=(8.8, 5.15), layout='constrained')
    for (name, label), panels in zip(LABELS.items(), axes):
        group = rows.loc[rows.example == name].sort_values('witness_order')
        a = group.iloc[0]
        u, v = int(a.anchor_u), int(a.anchor_v)
        ref = 1000 * depth(pairs[int(a.anchor)])[v-2:v+3:2, u-2:u+3:2]
        panels[0].imshow(ref - a.reference_center_mm, vmin=-100, vmax=100, cmap='RdBu_r')
        panels[0].set_title(f'{label}\nReference stencil', fontsize=9)
        for ax, row in zip(panels[1:], group.itertuples()):
            u, v = int(row.witness_u), int(row.witness_v)
            patch = 1000 * depth(pairs[int(row.witness_id)])[v-1:v+2, u-1:u+2]
            values = np.where(patch > 0, patch - row.projected_mm, np.nan)
            np.testing.assert_allclose(values[1, 1], row.residual_mm, atol=1e-6)
            color = plt.get_cmap('RdBu_r').copy()
            color.set_bad('#bebebe')
            image = ax.imshow(values, vmin=-100, vmax=100, cmap=color)
            state = {'free': 'free', 'hit': 'surface hit', 'unclean_patch': 'unclean'}[row.state]
            ax.set_title(f'View {row.witness_order + 1} · {state}\n{row.residual_mm:+.1f} mm', fontsize=9)
        for ax in panels:
            ax.add_patch(Rectangle((.5, .5), 1, 1, fill=False, lw=1.8, edgecolor='#202020'))
            ax.set(xticks=[], yticks=[])
    fig.colorbar(image, ax=axes, orientation='horizontal', shrink=.6, pad=.05,
                 extend='both', label='Depth minus query depth (mm); gray = missing return')
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('examples', type=Path)
    parser.add_argument('tum', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    draw(pd.read_csv(args.examples), args.tum).savefig(args.output, dpi=160)


if __name__ == '__main__':
    main()
