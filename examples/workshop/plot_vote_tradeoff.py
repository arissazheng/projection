"""Plot boundary operating points from vote_tradeoff_rates.csv."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def draw(rates):
    fig, ax = plt.subplots(figsize=(6.8, 4.0), layout='constrained')
    styles = {(2, 2): ('#0072B2', 'o'), (4, 2): ('#D55E00', 's'),
              (4, 3): ('#009E73', '^'), (4, 4): ('#A45283', 'D')}
    for (views, votes), (color, marker) in styles.items():
        d = rates.query('views == @views and votes == @votes').sort_values('cutoff_mm')
        ax.plot(100 * d.disagreement, 100 * d.detection, c=color, marker=marker,
                ms=3, lw=1.5, label=f'{votes} of {views} views')
        common = d[d.cutoff_mm == 15]
        ax.scatter(100 * common.disagreement, 100 * common.detection, c=color,
                   marker=marker, s=62, edgecolor='white', linewidth=.7, zorder=4)
    ax.set(xlim=(0, 16), ylim=(0, 50), xlabel='Boundary surface reference disagreement (%)',
           ylabel='Boundary offset detection (%)')
    ax.grid(alpha=.18)
    ax.legend(frameon=False, ncol=2, loc='lower center', bbox_to_anchor=(.5, 1.02))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rates', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--capture-ready', action='store_true')
    args = parser.parse_args()
    fig = draw(pd.read_csv(args.rates))
    if args.capture_ready:
        import qualia
        qualia.save_figure(fig, args.output)
    else:
        fig.savefig(args.output)


if __name__ == '__main__':
    main()
