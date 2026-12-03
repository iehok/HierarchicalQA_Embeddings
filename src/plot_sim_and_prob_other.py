import argparse
import os
import sys
from collections import defaultdict
from itertools import chain
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import Config
from src.utils import load_json, load_np, save_np

config = Config()


def get_ids(layer_to_id_to_ids, id_to_ids_cur, l_cur, l_goal):
    if l_cur + 1 == l_goal:
        return id_to_ids_cur
    else:
        id_to_ids_nxt = {}
        for id_start, ids_cur in id_to_ids_cur.items():
            id_to_ids_nxt[id_start] = list(chain.from_iterable([layer_to_id_to_ids[l_cur + 1][str(id_cur)] for id_cur in ids_cur]))
        return get_ids(layer_to_id_to_ids, id_to_ids_nxt, l_cur + 1, l_goal)


def main(args):
    mapped_indices_dir = os.path.join(config.EXPERIMENT_DIR, f'mapped_indices/{args.strategy}/with_t={args.with_t}/{args.mapping_type}')
    prob_dir = os.path.join(config.EXPERIMENT_DIR, f'prob/{args.model_name_test}/{args.strategy}/with_t={args.with_t}/{args.mapping_type}')
    if not os.path.isdir(prob_dir):
        layer_to_declarative_sentences = {}
        for l in range(1, 5):
            declarative_sentences_path = os.path.join(config.DATA_DIR, f'declarative_sentences/{args.strategy}/with_t={args.with_t}/{l}.csv')
            declarative_sentences = pd.read_csv(declarative_sentences_path, header=None)[0].to_list()
            layer_to_declarative_sentences[l] = declarative_sentences

        tokenizer = AutoTokenizer.from_pretrained(args.model_name_test)
        model_nli = AutoModelForSequenceClassification.from_pretrained(args.model_name_test).to('cuda')
        idx_ent = [id for id, label in model_nli.config.id2label.items() if label == 'entailment'][0]
        print(model_nli.config.id2label, idx_ent)

        for diff in range(1, 4):
            for l in range(1, 5 - diff):
                l_start = l
                l_goal = l + diff
                print(l_start, l_goal)

                mapped_indices = load_np(os.path.join(mapped_indices_dir, f'{l_goal}→{l_start}.npy'))
                print(mapped_indices.shape)

                declarative_sentences_cur = layer_to_declarative_sentences[l_goal]
                declarative_sentences_pre = [layer_to_declarative_sentences[l_start][idx] for idx in mapped_indices]

                batch_size = 100
                n_batches = (len(declarative_sentences_cur) - 1) // batch_size + 1

                probs_ent_all = []
                for i in tqdm(range(n_batches)):
                    declarative_sentences_cur_batch = declarative_sentences_cur[i * batch_size:(i + 1) * batch_size]
                    declarative_sentences_pre_batch = declarative_sentences_pre[i * batch_size:(i + 1) * batch_size]
                    inputs = tokenizer(declarative_sentences_cur_batch, declarative_sentences_pre_batch, return_tensors='pt', truncation=True, padding=True).to('cuda')
                    with torch.no_grad():
                        outputs = model_nli(**inputs)
                    probs = torch.softmax(outputs.logits, dim=1)
                    probs_ent = probs[:, idx_ent].cpu().numpy()
                    probs_ent_all.append(probs_ent)
                probs_ent_all = np.concat(probs_ent_all, axis=0)
                print(probs_ent_all.shape)
                save_np(probs_ent_all, prob_dir, f'{l_goal}→{l_start}.npy')

                probs_ent_all = []
                for i in tqdm(range(n_batches)):
                    declarative_sentences_cur_batch = declarative_sentences_cur[i * batch_size:(i + 1) * batch_size]
                    declarative_sentences_pre_batch = declarative_sentences_pre[i * batch_size:(i + 1) * batch_size]
                    inputs = tokenizer(declarative_sentences_pre_batch, declarative_sentences_cur_batch, return_tensors='pt', truncation=True, padding=True).to('cuda')
                    with torch.no_grad():
                        outputs = model_nli(**inputs)
                    probs = torch.softmax(outputs.logits, dim=1)
                    probs_ent = probs[:, idx_ent].cpu().numpy()
                    probs_ent_all.append(probs_ent)
                probs_ent_all = np.concat(probs_ent_all, axis=0)
                print(probs_ent_all.shape)
                save_np(probs_ent_all, prob_dir, f'{l_start}→{l_goal}.npy')

    layer_to_prob1 = {f'{l + diff}→{l}': load_np(os.path.join(config.EXPERIMENT_DIR, f'prob/{args.model_name_test}/{args.strategy}/with_t={args.with_t}/{args.mapping_type}/{l + diff}→{l}.npy'))
                      for diff in range(1, 4) for l in range(1, 5 - diff)}
    fig_dir = os.path.join(config.FIGURE_DIR, f'prob1/{args.model_name_test}/{args.strategy}/with_t={args.with_t}')
    Path(fig_dir).mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(3, 1.5))
    parts = plt.violinplot(
        [layer_to_prob1['2→1'], layer_to_prob1['3→2'], layer_to_prob1['4→3'], layer_to_prob1['3→1'], layer_to_prob1['4→2'], layer_to_prob1['4→1']],
        showmeans=True,
        showextrema=True
    )
    cmap = plt.get_cmap('tab10')
    for i, body in enumerate(parts['bodies']):
        body.set_facecolor(cmap(i))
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
    plt.xticks([1, 2, 3, 4, 5, 6], ['2→1', '3→2', '4→3', '3→1', '4→2', '4→1'])
    plt.yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    plt.xlabel('Ent. Direction')
    plt.ylabel('Ent. Probability')
    plt.savefig(os.path.join(fig_dir, f'{args.mapping_type}.png'), dpi=300, bbox_inches='tight')

    layer_to_prob2 = {f'{l}→{l + diff}': load_np(os.path.join(config.EXPERIMENT_DIR, f'prob/{args.model_name_test}/{args.strategy}/with_t={args.with_t}/{args.mapping_type}/{l}→{l + diff}.npy'))
                      for diff in range(1, 4) for l in range(1, 5 - diff)}
    fig_dir = os.path.join(config.FIGURE_DIR, f'prob2/{args.model_name_test}/{args.strategy}/with_t={args.with_t}')
    Path(fig_dir).mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(3, 1.5))
    parts = plt.violinplot(
        [layer_to_prob2['1→2'], layer_to_prob2['2→3'], layer_to_prob2['3→4'], layer_to_prob2['1→3'], layer_to_prob2['2→4'], layer_to_prob2['1→4']],
        showmeans=True,
        showextrema=True
    )
    cmap = plt.get_cmap('tab10')
    for i, body in enumerate(parts['bodies']):
        body.set_facecolor(cmap(i))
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
    plt.xticks([1, 2, 3, 4, 5, 6], ['1→2', '2→3', '3→4', '1→3', '2→4', '1→4'])
    plt.yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    plt.xlabel('Ent. Direction')
    plt.ylabel('Ent. Probability')
    plt.savefig(os.path.join(fig_dir, f'{args.mapping_type}.png'), dpi=300, bbox_inches='tight')

    layer_to_prob = layer_to_prob1 | layer_to_prob2
    acc_all = np.zeros((4, 4))
    for i in range(1, 5):
        for j in range(1, 5):
            if i != j:
                prob = layer_to_prob[f'{i}→{j}']
                is_ent = [1 if p > (1 / 2) else 0 for p in prob]
                acc = np.mean(is_ent) * 100
                acc_all[i - 1][j - 1] = acc
    fig_dir = os.path.join(config.FIGURE_DIR, f'prob/{args.model_name_test}/{args.strategy}/with_t={args.with_t}')
    Path(fig_dir).mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(3, 3))
    im = ax.imshow(acc_all, cmap='Reds', vmin=0, vmax=80)
    # ax.imshow(acc_all, cmap='bwr', vmin=10, vmax=90)
    ax.set_xticks([0, 1, 2, 3], [1, 2, 3, 4])
    ax.set_yticks([0, 1, 2, 3], [1, 2, 3, 4])
    ax.set_xlabel('Hypothesis')
    ax.set_ylabel('Premise')
    for i in range(4):
        for j in range(4):
            if i != j:
                ax.text(j, i, f'{acc_all[i][j]:.2f}', ha='center', va='center', color='w')
    # ax.figure.colorbar(im)
    ax.figure.colorbar(im, shrink=0.8)
    plt.savefig(os.path.join(fig_dir, f'{args.mapping_type}.png'), dpi=300, bbox_inches='tight')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(sys.argv[0], conflict_handler='resolve')
    parser.add_argument('--mapping_type', type=str, default='prob')
    parser.add_argument('--model_name_encoder', type=str, default='WhereIsAI/UAE-Large-V1')
    parser.add_argument('--model_name_alignment', type=str, default='MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7')
    parser.add_argument('--model_name_test', type=str, default='cross-encoder/nli-deberta-v3-small')
    # parser.add_argument('--model_name_test', type=str, default='cross-encoder/nli-deberta-v3-base')
    # parser.add_argument('--model_name_test', type=str, default='MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli')
    # parser.add_argument('--model_name_test', type=str, default='dleemiller/finecat-nli-ultra-l')
    # parser.add_argument('--model_name_test', type=str, default='MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7')
    parser.add_argument('--strategy', type=str, default='+2')
    parser.add_argument('--with_t', action='store_true')
    args = parser.parse_args()
    main(args)

# python -B -m src.plot_sim_and_prob_other
# python -B -m src.plot_sim_and_prob_other --mapping_type sim
# python -B -m src.plot_sim_and_prob_other --strategy *2
# python -B -m src.plot_sim_and_prob_other --mapping_type sim --strategy *2
