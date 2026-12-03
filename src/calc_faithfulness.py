import argparse
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.clustering_embeddings import clustering
from src.config import Config
from src.utils import load_np, save_json

config = Config()


class Evaluator:
    def __init__(self, args):
        self.args = args
        self.task_name_to_data_names = {
            'sts': ['sts12', 'sts13', 'sts14', 'sts15', 'sts16', 'stsb', 'sickr'],
            'clustering': ['tng', 'sep2p', 'brp2p', 'brs2s', 'mrp2p', 'mrs2s', 'rdp2p'],
            'retrieval': ['msmarco', 'arguana', 'fqa', 'nfc', 'scidocs', 'scifact'],
        }
        self.task_name_to_evaluate_fn = {
            'sts': self.evaluate_sts,
            'clustering': self.evaluate_clustering,
            'retrieval': self.evaluate_retrieval,
        }

    def evaluate(self):
        return self.task_name_to_evaluate_fn[self.args.task_name]()

    def evaluate_sts(self):
        layer_to_mapped_indices = {}
        for l in range(2, 5):
            mapped_indices_dir = os.path.join(config.EXPERIMENT_DIR, f'mapped_indices/{self.args.strategy}/with_t={self.args.with_t}/prob')
            mapped_indices = torch.from_numpy(load_np(os.path.join(mapped_indices_dir, f'{l}→{l - 1}.npy'))).to('cuda')
            layer_to_mapped_indices[l] = mapped_indices

        data_names = self.task_name_to_data_names[self.args.task_name]
        name_to_layer_to_probs = {}
        for name in data_names:
            layer_to_probs = {}
            for l in range(1, 5):
                logits_dir = os.path.join(config.EXPERIMENT_DIR, f'logits/{self.args.strategy}/with_t={self.args.with_t}/{l}/sts/{name}')
                logits = torch.from_numpy(load_np(os.path.join(logits_dir, 'test.npy'))).to('cuda')
                probs = F.sigmoid(logits)
                layer_to_probs[l] = probs
            name_to_layer_to_probs[name] = layer_to_probs

        # faithfulness
        for l in range(2, 5):
            print(l)
            for thr in range(1, 10):
                print(thr)
                c_yes_then_p_yes_data = []
                p_no_then_c_no_data = []
                faithfulness_data = []
                for name in data_names:
                    ans_child = torch.where(name_to_layer_to_probs[name][l] > thr / 10, 1.0, 0.0)
                    ans_parent = torch.where(name_to_layer_to_probs[name][l - 1] > thr / 10, 1.0, 0.0)
                    ans_parent = ans_parent[:, :, layer_to_mapped_indices[l]]
                    # ---
                    n_yes_child = ans_child.sum()
                    n_yes_both = (ans_child * ans_parent).sum()
                    c_yes_then_p_yes = n_yes_both / n_yes_child * 100
                    c_yes_then_p_yes_data.append(c_yes_then_p_yes.cpu().item())
                    # ---
                    ans_reverse_child = 1.0 - ans_child
                    ans_reverse_parent = 1.0 - ans_parent
                    n_no_parent = ans_reverse_parent.sum()
                    n_no_both = (ans_reverse_child * ans_reverse_parent).sum()
                    p_no_then_c_no = n_no_both / n_no_parent * 100
                    p_no_then_c_no_data.append(p_no_then_c_no.cpu().item())
                    # ---
                    faithfulness = (c_yes_then_p_yes + p_no_then_c_no) / 2
                    faithfulness_data.append(faithfulness.cpu().item())
                c_yes_then_p_yes_mean = np.mean(c_yes_then_p_yes_data)
                p_no_then_c_no_mean = np.mean(p_no_then_c_no_data)
                faithfulness_mean = np.mean(faithfulness_data)
                print(f'c_yes_then_p_yes: {c_yes_then_p_yes_mean}')
                print(f'p_no_then_c_no: {p_no_then_c_no_mean}')
                print(f'faithfulness: {faithfulness_mean}')

    def evaluate_clustering(self):
        pass

    def evaluate_retrieval(self):
        pass


def main(args):
    evaluator = Evaluator(args)
    evaluator.evaluate()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(sys.argv[0], conflict_handler='resolve')
    parser.add_argument('--model_name_encoder', type=str, default='WhereIsAI/UAE-Large-V1')
    parser.add_argument('--strategy', type=str, default='+2')
    parser.add_argument('--task_name', type=str, default='sts')
    parser.add_argument('--with_t', action='store_true')
    args = parser.parse_args()
    main(args)

# python -B -m src.calc_faithfulness --task_name sts
# python -B -m src.calc_faithfulness --task_name clustering
# python -B -m src.calc_faithfulness --task_name retrieval
