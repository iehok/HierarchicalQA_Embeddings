import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from src.config import Config

config = Config()


def main(args):
    with open(os.path.join(config.EXPERIMENT_DIR, f'results/{args.strategy}/with_t={args.with_t}/{args.task_name}/scores.json')) as f:
        results_score = json.load(f)

    with open(os.path.join(config.EXPERIMENT_DIR, f'results/{args.strategy}/with_t={args.with_t}/{args.task_name}/cl.json')) as f:
        results_cl = json.load(f)

    with open(os.path.join(config.EXPERIMENT_DIR, f'results/{args.strategy}/with_t={args.with_t}/{args.task_name}/scores_random.json')) as f:
        results_score_random = json.load(f)

    with open(os.path.join(config.EXPERIMENT_DIR, f'results/{args.strategy}/with_t={args.with_t}/{args.task_name}/cl_random.json')) as f:
        results_cl_random = json.load(f)

    seed_range = list(range(1, 6))
    n_questions_range = [213, 861, 3462, 13914]

    layer_to_score = {l: [np.mean([np.mean(results_score_random[str(l)][str(nq)][str(args.thr)][str(seed)]) for seed in seed_range]) for nq in n_questions_range[:l - 1]] for l in range(2, 5)}
    layer_to_score_std = {l: [np.std([np.mean(results_score_random[str(l)][str(nq)][str(args.thr)][str(seed)]) for seed in seed_range]) for nq in n_questions_range[:l - 1]] for l in range(2, 5)}
    layer_to_cl = {l: [np.mean([np.mean(results_cl_random[str(l)][str(nq)][str(args.thr)][str(seed)]) for seed in seed_range]) for nq in n_questions_range[:l - 1]] for l in range(2, 5)}
    layer_to_cl_std = {l: [np.std([np.mean(results_cl_random[str(l)][str(nq)][str(args.thr)][str(seed)]) for seed in seed_range]) for nq in n_questions_range[:l - 1]] for l in range(2, 5)}

    layer_to_score[1] = [np.mean(results_score['1'][str(args.thr)])]
    layer_to_score_std[1] = [0]
    layer_to_cl[1] = [np.mean(results_cl['1'][str(args.thr)])]
    layer_to_cl_std[1] = [0]
    for l in range(2, 5):
        layer_to_score[l].append(np.mean(results_score[str(l)][str(args.thr)]))
        layer_to_score_std[l].append(0)
        layer_to_cl[l].append(np.mean(results_cl[str(l)][str(args.thr)]))
        layer_to_cl_std[l].append(0)

    print(layer_to_score)
    print(layer_to_cl)

    fig_dir = os.path.join(config.FIGURE_DIR, f'scores_and_cl_random/{args.strategy}/with_t={args.with_t}/{args.task_name}')
    Path(fig_dir).mkdir(parents=True, exist_ok=True)

    task_name_to_ylabel = {
        'sts': 'Spearman ↑',
        'clustering': 'V-Measure ↑',
        'retrieval': 'nDCG@10 ↑',
    }

    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
    markers = ['o', '^', 's', 'p']
    fig = plt.figure(figsize=(2, 2))
    for l in range(1, 5):
        for i in range(l):
            # plt.scatter(layer_to_cl[l][i], layer_to_score[l][i], color=colors[l - 1], marker=markers[i], facecolors='none')
            # plt.errorbar(layer_to_cl[l][i], layer_to_score[l][i], yerr=layer_to_score_std[l][i], color=colors[l - 1],
            #              marker=markers[i], markerfacecolor='none', markersize=3, markeredgewidth=0.5, elinewidth=0.5, capsize=1, capthick=0.5)
            plt.errorbar(layer_to_cl[l][i], layer_to_score[l][i], xerr=layer_to_cl_std[l][i], yerr=layer_to_score_std[l][i], color=colors[l - 1],
                         marker=markers[i], markersize=3, markeredgewidth=0.5, elinewidth=0.5, capsize=1, capthick=0.5)
    # plt.gca().xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    plt.gca().yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    plt.xlabel('Cognitive Load ↓')
    plt.ylabel(task_name_to_ylabel[args.task_name])
    plt.grid(visible=True)
    # plt.legend(fontsize=8)
    # plt.savefig(os.path.join(fig_dir, f'{args.thr}.png'), dpi=300, bbox_inches='tight')
    color_handles = [
        Line2D([0], [0],
               marker='o',
            #    markerfacecolor='none',
               color=colors[l - 1],
               linestyle='None',
               markersize=5,
               label=f'Level {l}')
        for l in range(1, 5)
    ]
    marker_handles = [
        Line2D([0], [0],
               marker=markers[i],
            #    markerfacecolor='none',
               color='k',
               linestyle='None',
               markersize=5,
               label=f'#Q {nq}')
        for i, nq in enumerate(n_questions_range)
    ]
    fig.subplots_adjust(
        left=0.25,
        right=0.95,
        bottom=0.25,
        top=0.95
    )
    handles = color_handles + marker_handles
    fig.legend(ncols=2, handles=handles, loc='center', bbox_to_anchor=(0.7, 0.4), handletextpad=0, columnspacing=0, fontsize=5)
    plt.savefig(os.path.join(fig_dir, f'_{args.thr}.png'), dpi=300)

    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
    markers = ['o', '^', 's', 'p']
    fig = plt.figure(figsize=(2, 2))
    for l in range(1, 5):
        for i in range(l):
            plt.scatter(layer_to_cl[l][i], layer_to_score[l][i], color=colors[l - 1], marker=markers[i], facecolors='none')
    # plt.gca().xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    plt.gca().yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    plt.xlabel('Cognitive Load ↓')
    plt.ylabel(task_name_to_ylabel[args.task_name])
    plt.grid(visible=True)
    # plt.legend(fontsize=8)
    # plt.savefig(os.path.join(fig_dir, f'{args.thr}.png'), dpi=300, bbox_inches='tight')
    color_handles = [
        Line2D([0], [0],
               marker='o',
               markerfacecolor='none',
               color=colors[l - 1],
               linestyle='None',
               markersize=5,
               label=f'Level {l}')
        for l in range(1, 5)
    ]
    marker_handles = [
        Line2D([0], [0],
               marker=markers[i],
               markerfacecolor='none',
               color='k',
               linestyle='None',
               markersize=5,
               label=f'#Q {nq}')
        for i, nq in enumerate(n_questions_range)
    ]
    fig.subplots_adjust(
        left=0.25,
        right=0.95,
        bottom=0.25,
        top=0.95
    )
    handles = color_handles + marker_handles
    fig.legend(ncols=2, handles=handles, loc='center', bbox_to_anchor=(0.7, 0.4), handletextpad=0, columnspacing=0, fontsize=5)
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

# python -B -m src.plot_scores_and_cl_random --task_name sts
# python -B -m src.plot_scores_and_cl_random --task_name clustering
# python -B -m src.plot_scores_and_cl_random --task_name retrieval
