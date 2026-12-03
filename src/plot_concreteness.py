import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from wordtangible import word_concreteness

from src.config import Config

config = Config()


def _get_tokens(text: str, include_stopwords: bool = False):
    # https://github.com/jrrobison1/wordtangible/blob/main/wordtangible/concrete.py
    tokens = [token for token in word_tokenize(text.lower()) if token.isalpha()]
    if not include_stopwords:
        stop_words = set(stopwords.words('english'))
        tokens = [token for token in tokens if token not in stop_words]
    return tokens


def main():
    layers = list(range(1, 5))

    layer_to_concreteness = {}
    for l in layers:
        questions_dir = os.path.join(config.DATA_DIR, 'questions/+2/with_t=False')
        question_info = pd.read_json(os.path.join(questions_dir, f'{l}.jsonl'), lines=True).to_dict('records')
        questions = [d['question'] for d in question_info]
        concreteness_all = [np.mean([word_concreteness(w) if word_concreteness(w) is not None else 5 for w in _get_tokens(q)]) for q in questions]
        layer_to_concreteness[l] = concreteness_all

    fig = plt.figure(figsize=(1.5, 1.5))
    parts = plt.violinplot(
        [layer_to_concreteness[1], layer_to_concreteness[2], layer_to_concreteness[3], layer_to_concreteness[4]],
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
    plt.yticks([1, 2, 3, 4, 5])
    plt.xlabel('Level')
    plt.ylabel('Concreteness')
    fig.subplots_adjust(
                left=0.4,
                right=0.95,
                bottom=0.3,
                top=0.95
            )
    plt.savefig(os.path.join(os.path.join(config.FIGURE_DIR, 'concreteness.png')), dpi=300)
    


if __name__ == '__main__':
    main()

# python -B -m src.plot_concreteness
