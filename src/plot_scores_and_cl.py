import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.config import Config

config = Config()


def main(args):
    layer_range = list(range(0, 5))

    with open(os.path.join(config.EXPERIMENT_DIR, f'results/{args.strategy}/with_t={args.with_t}/{args.task_name}/scores.json')) as f:
        layer_to_thr_to_scores = json.load(f)

    with open(os.path.join(config.EXPERIMENT_DIR, f'results/{args.strategy}/with_t={args.with_t}/{args.task_name}/cl.json')) as f:
        layer_to_thr_to_cl = json.load(f)

    layer_to_score = {l: np.mean(layer_to_thr_to_scores[str(l)][str(args.thr)]) for l in layer_range}
    layer_to_cl = {l: np.mean(layer_to_thr_to_cl[str(l)][str(args.thr)]) for l in layer_range}

    fig_dir = os.path.join(config.FIGURE_DIR, f'scores_and_cl/{args.strategy}/with_t={args.with_t}/{args.task_name}')
    Path(fig_dir).mkdir(parents=True, exist_ok=True)

    # task_name_to_xticks = {
    #     'sts': [0, 100, 200, 300],
    #     'clustering': [0, 100, 200],
    # }
    # task_name_to_yticks = {
    #     'sts': [60, 65, 70, 75, 80],
    #     'clustering': [0, 10, 20, 30, 40],
    # }
    task_name_to_ylabel = {
        'sts': 'Spearman (STS) ↑',
        'clustering': 'V-Measure (Clustering) ↑',
        'retrieval': 'NDCG@10 (Retrieval) ↑',
    }

    colors = ['black', 'tab:blue', 'tab:orange', 'tab:green', 'tab:red']
    markers = ['X', 'o', '^', 's', 'p']
    plt.figure(figsize=(2, 2))
    for l in layer_range:
        plt.scatter(layer_to_cl[l], layer_to_score[l], color=colors[l], marker=markers[l], label='Baseline' if l == 0 else f'Layer {l}')
    for l in range(1, 4):
        plt.plot([layer_to_cl[l], layer_to_cl[l + 1]], [layer_to_score[l], layer_to_score[l + 1]], color='grey', linewidth=0.3, linestyle='--')
    # plt.xticks(task_name_to_xticks[args.task_name])
    # plt.yticks(task_name_to_yticks[args.task_name])
    plt.xlabel('Cognitive Load ↓')
    plt.ylabel(task_name_to_ylabel[args.task_name])
    plt.grid(visible=True)
    plt.legend(fontsize=8)
    plt.savefig(os.path.join(fig_dir, f'{args.thr}.png'), dpi=300, bbox_inches='tight')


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

# python -B -m src.plot_scores_and_cl --task_name sts
# python -B -m src.plot_scores_and_cl --task_name clustering
# python -B -m src.plot_scores_and_cl --task_name retrieval
