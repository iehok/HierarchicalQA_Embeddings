import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from src.config import Config

config = Config()


def main(args):
    with open(os.path.join(config.EXPERIMENT_DIR, f'results/{args.strategy}/with_t={args.with_t}/{args.task_name}/scores.json')) as f:
        layer_to_thr_to_scores = json.load(f)

    with open(os.path.join(config.EXPERIMENT_DIR, f'results/{args.strategy}/with_t={args.with_t}/{args.task_name}/cl.json')) as f:
        layer_to_thr_to_cl = json.load(f)

    with open(os.path.join(config.EXPERIMENT_DIR, f'results/{args.strategy}/with_t={args.with_t}/{args.task_name}/cl_reduced.json')) as f:
        layer_to_thr_to_cl_reduced = json.load(f)

    layer_to_score = {l: np.mean(layer_to_thr_to_scores[str(l)][str(args.thr)]) for l in range(0, 5)}
    layer_to_cl = {l: np.mean(layer_to_thr_to_cl[str(l)][str(args.thr)]) for l in range(0, 5)}
    layer_to_cl_reduced = {l: np.mean(layer_to_thr_to_cl_reduced[str(l)][str(args.thr)]) for l in range(2, 5)}

    print(layer_to_score)

    fig_dir = os.path.join(config.FIGURE_DIR, f'scores_and_cl_reduced/{args.strategy}/with_t={args.with_t}/{args.task_name}')
    Path(fig_dir).mkdir(parents=True, exist_ok=True)

    task_name_to_ylabel = {
        'sts': 'Spearman ↑',
        'clustering': 'V-Measure ↑',
        'retrieval': 'nDCG@10 ↑',
    }

    colors = ['black', 'tab:blue', 'tab:orange', 'tab:green', 'tab:red']
    markers = ['X', 'o', '^', 's', 'p']
    fig = plt.figure(figsize=(2, 2))
    for l in range(0, 5):
        plt.scatter(layer_to_cl[l], layer_to_score[l], color=colors[l], marker=markers[l], label='Baseline' if l == 0 else f'Level {l}')
    for l in range(2, 5):
        plt.scatter(layer_to_cl_reduced[l], layer_to_score[l], color=colors[l], marker=markers[l], facecolors='none', label='Q-Align' if l == 2 else None)
    for l in range(1, 4):
        plt.plot([layer_to_cl[l], layer_to_cl[l + 1]], [layer_to_score[l], layer_to_score[l + 1]], color='grey', linewidth=0.3, linestyle='--')
    plt.plot([layer_to_cl[1], layer_to_cl_reduced[2]], [layer_to_score[1], layer_to_score[2]], color='grey', linewidth=0.3, linestyle='-.')
    for l in range(2, 4):
        plt.plot([layer_to_cl_reduced[l], layer_to_cl_reduced[l + 1]], [layer_to_score[l], layer_to_score[l + 1]], color='grey', linewidth=0.3, linestyle='-.')
    plt.gca().yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    plt.xlabel('Cognitive Load ↓')
    plt.ylabel(task_name_to_ylabel[args.task_name])
    plt.grid(visible=True)
    plt.legend(fontsize=7)
    fig.subplots_adjust(
        left=0.25,
        right=0.95,
        bottom=0.25,
        top=0.95
    )
    plt.savefig(os.path.join(fig_dir, f'{args.thr}.png'), dpi=300)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(sys.argv[0], conflict_handler='resolve')
    parser.add_argument('--thr', type=int, default=5)
    parser.add_argument('--model_name_decoder', type=str, default='gpt-4o-mini')
    parser.add_argument('--model_name_encoder', type=str, default='WhereIsAI/UAE-Large-V1')
    parser.add_argument('--task_name', type=str, default='sts')
    parser.add_argument('--strategy', type=str, default='+2')
    parser.add_argument('--with_t', action='store_true')
    args = parser.parse_args()
    main(args)

# python -B -m src.plot_scores_and_cl_reduced --task_name sts
# python -B -m src.plot_scores_and_cl_reduced --task_name clustering
# python -B -m src.plot_scores_and_cl_reduced --task_name retrieval
