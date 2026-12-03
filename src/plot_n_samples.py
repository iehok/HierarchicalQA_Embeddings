import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import LogLocator

from src.config import Config
from src.utils import load_json

config = Config()


def main():
    layer_to_n_samples = {}
    for l in range(1, 5):
        id_to_indices = load_json(os.path.join(config.EXPERIMENT_DIR, f'indices/{l}.json'))
        layer_to_n_samples[l] = [len(indices) for indices in id_to_indices.values()]

    plt.figure(figsize=(1.5, 1.5))
    parts = plt.violinplot(
        [layer_to_n_samples[1], layer_to_n_samples[2], layer_to_n_samples[3], layer_to_n_samples[4]],
        showmeans=True,
        showextrema=True
    )
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
    for body, color in zip(parts['bodies'], colors):
        body.set_facecolor(color)
        body.set_edgecolor('black')
        body.set_linewidth(0.5)
        body.set_alpha(1.0)
    parts['cbars'].set_color('black')
    parts['cbars'].set_linewidth(0.5)
    parts['cmins'].set_color('black')
    parts['cmins'].set_linewidth(0.5)
    parts['cmaxes'].set_color('black')
    parts['cmaxes'].set_linewidth(0.5)
    parts['cmeans'].set_color('black')
    parts['cmeans'].set_linewidth(0.5)
    plt.yscale('log')
    plt.xticks([1, 2, 3, 4])
    plt.yticks([1, 10, 100, 1000, 10000, 100000, 1000000])
    ax = plt.gca()
    ax.yaxis.set_minor_locator(LogLocator(numticks=99, subs=np.arange(0.2, 1.0, 0.1)))
    plt.xlabel('Level')
    plt.ylabel('# Samples')
    plt.savefig(os.path.join(config.FIGURE_DIR, 'n_samples.png'), dpi=300, bbox_inches='tight')


if __name__ == '__main__':
    main()

# python -B -m src.plot_n_samples
