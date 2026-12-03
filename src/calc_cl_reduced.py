import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.clustering_embeddings import clustering
from src.config import Config
from src.utils import load_np, save_json

config = Config()


class Evaluator:
    def __init__(self, args, mapped_indices):
        self.args = args
        self.mapped_indices = mapped_indices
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
        questions_source_path = os.path.join(config.DATA_DIR, f'questions_train/{self.args.strategy}/with_t={self.args.with_t}/{self.args.l}.jsonl')
        self.questions_source = pd.read_json(questions_source_path, lines=True).to_dict('records')

    def evaluate(self):
        return self.task_name_to_evaluate_fn[self.args.task_name]()

    def evaluate_sts(self):
        data_names = self.task_name_to_data_names[self.args.task_name]
        cl_all = []
        for name in data_names:
            print(name)

            logits_dir = os.path.join(config.EXPERIMENT_DIR, f'logits/{args.strategy}/with_t={args.with_t}/{self.args.l}/sts/{name}')
            logits = load_np(os.path.join(logits_dir, 'test.npy'))
            logits = torch.from_numpy(logits)

            assert logits.size(0) == 2

            probs = F.sigmoid(logits)
            qa_embs = torch.where(probs > self.args.thr / 10, 1.0, 0.0)

            qa_emb1 = qa_embs[0]
            qa_emb2 = qa_embs[1]

            cl_sum = 0
            for e1, e2 in zip(qa_emb1, qa_emb2):
                indices_dup = torch.where((e1 > 0.5) & (e2 > 0.5))[0].tolist()
                indices_dup = [self.questions_source[idx]['idx_original'] for idx in indices_dup]
                indices_dup_mapped = self.mapped_indices[indices_dup].tolist()
                indices_pre_used = set(indices_dup_mapped)
                cl_sum += len(indices_pre_used)
            cl = cl_sum / qa_emb1.size(0)
            print(cl)

            cl_all.append(cl)

        return cl_all

    def evaluate_clustering(self):
        data_names = self.task_name_to_data_names[self.args.task_name]
        cl_all = []
        for name in data_names:
            print(name)

            data_path = os.path.join(config.DATA_DIR, f'clustering/{name}/test.jsonl')
            data = pd.read_json(data_path, lines=True).to_dict('records')

            logits_dir = os.path.join(config.EXPERIMENT_DIR, f'logits/{args.strategy}/with_t={args.with_t}/{self.args.l}/clustering/{name}')
            logits = load_np(os.path.join(logits_dir, 'test.npy'))
            logits = torch.from_numpy(logits)

            probs = F.sigmoid(logits)
            qa_embs = torch.where(probs > self.args.thr / 10, 1.0, 0.0)

            cl_task = []
            emb_range = (0, 0)
            for d in data:
                labels = d['labels']
                emb_range = (emb_range[0], emb_range[1] + len(d['sentences']))
                emb = qa_embs[emb_range[0]:emb_range[1]]

                cluster_id_to_indices_sorted, _ = clustering(emb, len(set(labels)))

                cl_sum = 0
                for cluster_id, indices in cluster_id_to_indices_sorted.items():
                    emb_sub = emb[indices]
                    indices_all = torch.where(emb_sub.all(dim=0))[0].tolist()
                    indices_all = [self.questions_source[idx]['idx_original'] for idx in indices_all]
                    indices_all_mapped = self.mapped_indices[indices_all].tolist()
                    indices_pre_used = set(indices_all_mapped)
                    cl_sum += len(indices_pre_used)
                cl = cl_sum / len(cluster_id_to_indices_sorted)
                cl_task.append(cl)

                emb_range = (emb_range[1], emb_range[1])

            cl_avg = np.mean(cl_task)
            print(cl_avg)
            cl_all.append(cl_avg)

        return cl_all

    def evaluate_retrieval(self):
        data_names = self.task_name_to_data_names[self.args.task_name]
        cl_all = []
        for name in data_names:
            print(name)

            types = ['corpus', 'queries']

            type_to_embs = {}
            for type in types:
                logits_dir = os.path.join(config.EXPERIMENT_DIR, f'logits/{args.strategy}/with_t={args.with_t}/{self.args.l}/retrieval/{name}/test')
                logits = load_np(os.path.join(logits_dir, f'{type}.npy'))
                logits = torch.from_numpy(logits)
                probs = F.sigmoid(logits)
                qa_embs = torch.where(probs > self.args.thr / 10, 1.0, 0.0)
                qa_embs = qa_embs.to('cuda')
                type_to_embs[type] = qa_embs

            cl_sum = 0
            for query_emb in type_to_embs['queries']:
                sim = F.normalize(query_emb.unsqueeze(0), dim=1) @ F.normalize(type_to_embs['corpus'], dim=1).T
                max_idx = None
                if name in ['arguana']:
                    max_idx = torch.argsort(sim, dim=1, descending=True)[0, 1]
                else:
                    max_idx = torch.argsort(sim, dim=1, descending=True)[0, 0]
                corpus_emb = type_to_embs['corpus'][max_idx]
                indices_dup = torch.where((query_emb > 0.5) & (corpus_emb > 0.5))[0].cpu().tolist()
                indices_dup = [self.questions_source[idx]['idx_original'] for idx in indices_dup]
                indices_dup_mapped = self.mapped_indices[indices_dup].tolist()
                indices_pre_used = set(indices_dup_mapped)
                cl_sum += len(indices_pre_used)
            cl = cl_sum / type_to_embs['queries'].size(0)
            print(cl)

            cl_all.append(cl)

        return cl_all


def main(args):
    layer_to_thr_to_cl = {}
    for l in range(2, 5):
        print(l)

        mapped_indices = torch.from_numpy(load_np(os.path.join(config.EXPERIMENT_DIR, f'mapped_indices/{args.strategy}/with_t={args.with_t}/prob/{l}→{l - 1}.npy')))

        thr_range = list(range(1, 10))
        thr_to_cl = {}
        for thr in thr_range:
            print(thr)

            args.task_name = args.task_name
            args.l = l
            args.thr = thr
            evaluator = Evaluator(args, mapped_indices)
            cl = evaluator.evaluate()

            thr_to_cl[thr] = cl

        layer_to_thr_to_cl[l] = thr_to_cl

    cl_dir = os.path.join(config.EXPERIMENT_DIR, f'results/{args.strategy}/with_t={args.with_t}/{args.task_name}')
    save_json(layer_to_thr_to_cl, cl_dir, 'cl_reduced.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(sys.argv[0], conflict_handler='resolve')
    parser.add_argument('--model_name_encoder', type=str, default='WhereIsAI/UAE-Large-V1')
    parser.add_argument('--task_name', type=str, default='sts')
    parser.add_argument('--strategy', type=str, default='+2')
    parser.add_argument('--with_t', action='store_true')
    args = parser.parse_args()
    main(args)

# python -B -m src.calc_cl_reduced --task_name sts
# python -B -m src.calc_cl_reduced --task_name clustering
# python -B -m src.calc_cl_reduced --task_name retrieval
