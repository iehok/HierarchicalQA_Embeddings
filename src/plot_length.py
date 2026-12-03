import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

from src.config import Config

config = Config()


def main():
    layer_to_length = {}
    for l in range(1, 5):
        questions_dir = os.path.join(config.DATA_DIR, 'questions/+2/with_t=False')
        question_info = pd.read_json(os.path.join(questions_dir, f'{l}.jsonl'), lines=True).to_dict('records')
        questions = [d['question'] for d in question_info]
        layer_to_length[l] = [len(q) for q in questions]

    fig = plt.figure(figsize=(1.5, 1.5))
    parts = plt.violinplot(
        [layer_to_length[1], layer_to_length[2], layer_to_length[3], layer_to_length[4]],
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
    plt.xticks([1, 2, 3, 4])
    plt.yticks([0, 50, 100, 150])
    plt.xlabel('Level')
    plt.ylabel('Length')
    fig.subplots_adjust(
            left=0.4,
            right=0.95,
            bottom=0.3,
            top=0.95
        )
    plt.savefig(os.path.join(os.path.join(config.FIGURE_DIR, 'length.png')), dpi=300)


if __name__ == '__main__':
    main()

# python -B -m src.plot_length
