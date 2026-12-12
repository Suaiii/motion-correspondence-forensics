"""Render P0.8 development AUROC and stochastic training loss trajectories."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    results = json.loads(args.summary.read_text())
    colors = {'statistics':'#767676', 'semantic':'#009E73', 'i1d1':'#0072B2',
              'i1d0':'#D55E00', 'input_lif_ema':'#AA4499'}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    steps = sorted(int(s) for s in results['pooled'])
    for arm, color in colors.items():
        rows = [seed[arm] for seed in results['per_seed'].values() if arm in seed]
        if not rows:
            continue
        for row in rows:
            axes[0].plot(steps, [row[str(step)]['exact']['macro']['point'] for step in steps],
                         color=color, alpha=.28, linewidth=1)
            loss = row[str(steps[-1])]['receipt']['history']
            axes[1].plot([entry['update'] for entry in loss], [entry['loss'] for entry in loss],
                         color=color, alpha=.6, linewidth=1.1, marker='.', markersize=3)
        if arm in results['pooled'][str(steps[0])]['arms']:
            mean = [results['pooled'][str(step)]['arms'][arm]['exact'] for step in steps]
            axes[0].plot(steps, [m['point'] for m in mean], color=color, marker='o', label=arm)
            axes[0].fill_between(steps, [m['ci95'][0] for m in mean],
                                 [m['ci95'][1] for m in mean], color=color, alpha=.10)
        else:
            axes[0].plot(steps, [rows[0][str(s)]['exact']['macro']['point'] for s in steps],
                         color=color, marker='o', linestyle='--', label='input LIF + EMA (seed 17)')
    axes[0].axhline(results['probe_macro'], linestyle=':', color='#333333', label='P0.7 cadence probe')
    axes[0].set(xlabel='Optimizer updates', ylabel='Development macro AUROC', xticks=steps)
    axes[1].set(xlabel='Optimizer updates', ylabel='Sampled update BCE', xticks=steps)
    axes[0].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#dddddd')
    fig.savefig(args.output, metadata={'Date': None})


if __name__ == '__main__':
    main()
