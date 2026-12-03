import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator

from src.config import Config

config = Config()


def main(args):
    layer_range = list(range(0, 5))
    thr_range = list(range(1, 10))

    with open(os.path.join(config.EXPERIMENT_DIR, f'results/{args.strategy}/with_t={args.with_t}/{args.task_name}/scores.json')) as f:
        layer_to_thr_to_scores = json.load(f)

    with open(os.path.join(config.EXPERIMENT_DIR, f'results/{args.strategy}/with_t={args.with_t}/{args.task_name}/cl.json')) as f:
        layer_to_thr_to_cl = json.load(f)

    with open(os.path.join(config.EXPERIMENT_DIR, f'results/{args.strategy}/with_t={args.with_t}/{args.task_name}/cl_reduced.json')) as f:
        layer_to_thr_to_cl_reduced = json.load(f)

    layer_to_scores = {l: [np.mean(layer_to_thr_to_scores[str(l)][str(thr)]) for thr in thr_range] for l in layer_range}
    layer_to_cl = {l: [np.mean(layer_to_thr_to_cl[str(l)][str(thr)]) for thr in thr_range] for l in layer_range}
    layer_to_cl_reduced = {l: [np.mean(layer_to_thr_to_cl_reduced[str(l)][str(thr)]) for thr in thr_range] for l in range(2, 5)}

    for l, scores in layer_to_scores.items():
        print(l, scores[4])

    fig_dir = os.path.join(config.FIGURE_DIR, f'thr/{args.strategy}/with_t={args.with_t}/{args.task_name}')
    Path(fig_dir).mkdir(parents=True, exist_ok=True)

    task_name_to_yticks = {
        'sts': [0, 20, 40, 60, 80, 100],
        'clustering': [0, 10, 20, 30, 40],
        'retrieval': [0, 10, 20, 30],
    }
    task_name_to_ylabel = {
        'sts': 'Spearman',
        'clustering': 'V-Measure',
        'retrieval': 'nDCG@10',
    }

    fig = plt.figure(figsize=(2, 2))
    colors = ['black', 'tab:blue', 'tab:orange', 'tab:green', 'tab:red']
    markers = ['X', 'o', '^', 's', 'p']
    plt.plot([thr / 10 for thr in thr_range], layer_to_scores[0], color=colors[0], marker=markers[0], markersize=3, linewidth=1, label='Baseline')
    for l in range(1, 5):
        plt.plot([thr / 10 for thr in thr_range], layer_to_scores[l], color=colors[l], marker=markers[l], markersize=3, linewidth=1, label=f'Level {l}')
    plt.xticks([thr / 10 for thr in range(1, 10, 2)])
    plt.yticks(task_name_to_yticks[args.task_name])
    plt.xlabel('Threshold')
    plt.ylabel(task_name_to_ylabel[args.task_name])
    plt.grid(visible=True)
    plt.legend(fontsize=3.5)
    fig.subplots_adjust(
        left=0.325,
        right=0.95,
        bottom=0.275,
        top=0.95
    )
    plt.savefig(os.path.join(fig_dir, 'thr_scores.png'), dpi=300)

    fig = plt.figure(figsize=(2, 2))
    colors = ['black', 'tab:blue', 'tab:orange', 'tab:green', 'tab:red']
    markers = ['X', 'o', '^', 's', 'p']
    plt.plot([thr / 10 for thr in thr_range], layer_to_cl[0], color=colors[0], marker=markers[0], markersize=3, linewidth=1, label='Baseline')
    for l in range(1, 5):
        plt.plot([thr / 10 for thr in thr_range], layer_to_cl[l], color=colors[l], marker=markers[l], markersize=3, linewidth=1, label=f'Level {l}')
    plt.xticks([thr / 10 for thr in range(1, 10, 2)])
    plt.yscale('log')
    plt.yticks([0.1, 1, 10, 100, 1000, 10000])
    plt.xlabel('Threshold')
    plt.ylabel('Cognitive Load')
    plt.grid(visible=True)
    plt.legend(fontsize=4)
    fig.subplots_adjust(
        left=0.325,
        right=0.95,
        bottom=0.275,
        top=0.95
    )
    plt.savefig(os.path.join(fig_dir, 'thr_cl.png'), dpi=300)

    fig = plt.figure(figsize=(2, 2))
    colors = ['black', 'tab:blue', 'tab:orange', 'tab:green', 'tab:red']
    markers = ['X', 'o', '^', 's', 'p']
    plt.plot([thr / 10 for thr in thr_range], layer_to_cl[0], color=colors[0], marker=markers[0], markersize=3, linewidth=1, label='Baseline')
    for l in range(1, 5):
        plt.plot([thr / 10 for thr in thr_range], layer_to_cl[l], color=colors[l], marker=markers[l], markersize=3, linewidth=1, label=f'Level {l}')
    for l in range(2, 5):
        plt.plot([thr / 10 for thr in thr_range], layer_to_cl_reduced[l], marker=markers[l], color=colors[l],
                 markersize=3, markerfacecolor='none', linewidth=1, linestyle='--', label='Q-Align' if l == 2 else None)
    plt.xticks([thr / 10 for thr in range(1, 10, 2)])
    plt.yscale('log')
    plt.yticks([1, 10, 100, 1000, 10000])
    ax = plt.gca()
    ax.yaxis.set_minor_locator(LogLocator(numticks=99, subs=np.arange(0.2, 1.0, 0.1)))
    plt.xlabel('Threshold')
    plt.ylabel('Cognitive Load')
    plt.grid(visible=True)
    plt.legend(fontsize=3.5, loc='upper right')
    fig.subplots_adjust(
        left=0.325,
        right=0.95,
        bottom=0.275,
        top=0.95
    )
    plt.savefig(os.path.join(fig_dir, 'thr_cl_reduced.png'), dpi=300)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(sys.argv[0], conflict_handler='resolve')
    parser.add_argument('--model_name_decoder', type=str, default='gpt-4o-mini')
    parser.add_argument('--model_name_encoder', type=str, default='WhereIsAI/UAE-Large-V1')
    parser.add_argument('--task_name', type=str, default='sts')
    parser.add_argument('--strategy', type=str, default='+2')
    parser.add_argument('--with_t', action='store_true')
    args = parser.parse_args()
    main(args)

# python -B -m src.plot_thr --task_name sts
# python -B -m src.plot_thr --task_name clustering
# python -B -m src.plot_thr --task_name retrieval
