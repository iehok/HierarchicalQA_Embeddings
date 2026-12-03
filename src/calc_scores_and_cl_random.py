import argparse
import os
import random
import sys

import numpy as np
import pandas as pd
import pytrec_eval
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import ndcg_score, v_measure_score

from src.clustering_embeddings import clustering
from src.config import Config
from src.utils import load_json, load_np, save_json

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
        random.seed(args.seed)
        self.indices_random = random.sample(list(range(args.nq_before)), args.nq_after)

    def evaluate(self):
        return self.task_name_to_evaluate_fn[self.args.task_name]()

    def evaluate_sts(self):
        data_names = self.task_name_to_data_names[self.args.task_name]
        scores_all = []
        cl_all = []
        for name in data_names:
            print(name)

            data_path = os.path.join(config.DATA_DIR, f'sts/{name}/test.jsonl')
            data = pd.read_json(data_path, lines=True).to_dict('records')
            scores = [d['score'] for d in data]

            logits_dir = os.path.join(config.EXPERIMENT_DIR, f'logits/{args.strategy}/with_t={args.with_t}/{self.args.l}/sts/{name}')
            logits = load_np(os.path.join(logits_dir, 'test.npy'))
            logits = torch.from_numpy(logits)
            logits = logits[:, :, self.indices_random]

            assert logits.size(0) == 2

            probs = F.sigmoid(logits)
            qa_embs = torch.where(probs > self.args.thr / 10, 1.0, 0.0)

            qa_emb1 = qa_embs[0]
            qa_emb2 = qa_embs[1]

            sim = F.cosine_similarity(qa_emb1, qa_emb2).tolist()
            corr = spearmanr(sim, scores)[0] * 100
            scores_all.append(corr)

            cl = (qa_emb1 * qa_emb2).sum(dim=1).mean().item()
            cl_all.append(cl)

        return scores_all, cl_all

    def evaluate_clustering(self):
        data_names = self.task_name_to_data_names[self.args.task_name]
        scores_all = []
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

            scores_task = []
            cl_task = []
            emb_range = (0, 0)
            for i, d in enumerate(data):
                labels = d['labels']
                emb_range = (emb_range[0], emb_range[1] + len(d['sentences']))
                emb = qa_embs[emb_range[0]:emb_range[1]]

                cluster_id_to_indices_sorted, _ = clustering(emb, len(set(labels)))

                preds = np.zeros(len(labels))
                for cluster_id, indices in cluster_id_to_indices_sorted.items():
                    for idx in indices:
                        preds[idx] = cluster_id
                v_measure = v_measure_score(labels, preds) * 100
                print(f'{i + 1}: {v_measure}')
                scores_task.append(v_measure)

                cl_sub = []
                for cluster_id, indices in cluster_id_to_indices_sorted.items():
                    emb_sub = emb[indices]
                    n_all_1 = emb_sub.all(dim=0).sum()
                    cl_sub.append(n_all_1)
                cl = np.mean(cl_sub)
                print(f'{i + 1}: {cl}')
                cl_task.append(cl)

                emb_range = (emb_range[1], emb_range[1])

            v_measure_avg = np.mean(scores_task)
            print(f'avg: {v_measure_avg}')
            scores_all.append(v_measure_avg)

            cl_avg = np.mean(cl_task)
            print(f'avg: {cl_avg}')
            cl_all.append(cl_avg)

        return scores_all, cl_all

    def evaluate_retrieval(self):
        data_names = self.task_name_to_data_names[self.args.task_name]
        scores_all = []
        cl_all = []
        for name in data_names:
            types = ['corpus', 'queries']

            type_to_embs = {}
            for type in types:
                logits_dir = os.path.join(config.EXPERIMENT_DIR, f'logits/{args.strategy}/with_t={args.with_t}/{self.args.l}/retrieval/{name}/test')
                logits = load_np(os.path.join(logits_dir, f'{type}.npy'))
                logits = torch.from_numpy(logits)
                logits = logits[:, self.indices_random]
                probs = F.sigmoid(logits)
                qa_embs = torch.where(probs > self.args.thr / 10, 1.0, 0.0)
                qa_embs = qa_embs.to('cuda')
                type_to_embs[type] = qa_embs

            type_to_ids = {}
            for type in types:
                data_path = os.path.join(config.DATA_DIR, f'retrieval/{name}/test/{type}.jsonl')
                data = pd.read_json(data_path, lines=True).to_dict('records')
                ids = [d['id'] for d in data]
                type_to_ids[type] = ids

            relevant_docs_path = os.path.join(config.DATA_DIR, f'retrieval/{name}/test/relevant_docs.json')
            relevant_docs = load_json(relevant_docs_path)

            scores_task = []
            cl_task = []
            batch_size = 128
            n_batches = (len(type_to_ids['queries']) - 1) // batch_size + 1
            for i in range(n_batches):
                query_ids = type_to_ids['queries'][i * batch_size:(i + 1) * batch_size]
                query_embs = type_to_embs['queries'][i * batch_size:(i + 1) * batch_size]
                sim = F.normalize(query_embs, dim=1) @ F.normalize(type_to_embs['corpus'], dim=1).T
                top_k = 10
                ranked_indices = None
                if name in ['arguana']:
                    ranked_indices = torch.argsort(sim, dim=1, descending=True)[:, 1:top_k + 1]
                else:
                    ranked_indices = torch.argsort(sim, dim=1, descending=True)[:, :top_k]
                for j, indices in enumerate(ranked_indices):
                    qrels = {str(query_ids[j]): relevant_docs[str(query_ids[j])]}
                    run = {str(query_ids[j]): {str(type_to_ids['corpus'][idx]): sim[j][idx].item() for idx in indices}}
                    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {'ndcg_cut.10'})
                    results = evaluator.evaluate(run)
                    ndcg = results[str(query_ids[j])]['ndcg_cut_10'] * 100
                    scores_task.append(ndcg)
                cl = (query_embs * type_to_embs['corpus'][ranked_indices[:, 0]]).sum(dim=1).tolist()
                cl_task += cl

            score_avg = np.mean(scores_task)
            scores_all.append(score_avg)

            cl_avg = np.mean(cl_task)
            cl_all.append(cl_avg)

            print(f'{name}: {score_avg}, {cl_avg}')

        return scores_all, cl_all


def main(args):
    layer_range = list(range(1, 5))
    thr_range = list(range(1, 10))
    seed_range = list(range(1, 6))
    n_questions_range = [213, 861, 3462, 13914]

    layer_to_nq_to_thr_to_seed_to_scores = {}
    layer_to_nq_to_thr_to_seed_to_cl = {}
    for l in layer_range:
        print(l)

        nq_to_thr_to_seed_to_scores = {}
        nq_to_thr_to_seed_to_cl = {}
        nq_before = n_questions_range[l - 1]
        for nq_after in n_questions_range[:l - 1]:
            print(nq_before, nq_after)

            thr_to_seed_to_scores = {}
            thr_to_seed_to_cl = {}
            for thr in thr_range:
                print(thr)

                seed_to_scores = {}
                seed_to_cl = {}
                for seed in seed_range:
                    print(seed)

                    args.l = l
                    args.nq_before = nq_before
                    args.nq_after = nq_after
                    args.thr = thr
                    args.seed = seed
                    evaluator = Evaluator(args)
                    scores, cl = evaluator.evaluate()

                    seed_to_scores[seed] = scores
                    seed_to_cl[seed] = cl

                thr_to_seed_to_scores[thr] = seed_to_scores
                thr_to_seed_to_cl[thr] = seed_to_cl

            nq_to_thr_to_seed_to_scores[nq_after] = thr_to_seed_to_scores
            nq_to_thr_to_seed_to_cl[nq_after] = thr_to_seed_to_cl

        layer_to_nq_to_thr_to_seed_to_scores[l] = nq_to_thr_to_seed_to_scores
        layer_to_nq_to_thr_to_seed_to_cl[l] = nq_to_thr_to_seed_to_cl

    scores_dir = os.path.join(config.EXPERIMENT_DIR, f'results/{args.strategy}/with_t={args.with_t}/{args.task_name}')
    save_json(layer_to_nq_to_thr_to_seed_to_scores, scores_dir, 'scores_random.json')

    cl_dir = os.path.join(config.EXPERIMENT_DIR, f'results/{args.strategy}/with_t={args.with_t}/{args.task_name}')
    save_json(layer_to_nq_to_thr_to_seed_to_cl, cl_dir, 'cl_random.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(sys.argv[0], conflict_handler='resolve')
    parser.add_argument('--task_name', type=str, default='sts')
    parser.add_argument('--strategy', type=str, default='+2')
    parser.add_argument('--with_t', action='store_true')
    args = parser.parse_args()
    main(args)

# python -B -m src.calc_scores_and_cl_random --task_name sts
# python -B -m src.calc_scores_and_cl_random --task_name clustering
# python -B -m src.calc_scores_and_cl_random --task_name retrieval

# python -B -m src.calc_scores_and_cl_random --task_name sts --with_t
# python -B -m src.calc_scores_and_cl_random --task_name clustering --with_t
# python -B -m src.calc_scores_and_cl_random --task_name retrieval --with_t
