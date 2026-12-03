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
    def __init__(self, args, mapped_indices):
        self.args = args
        self.mapped_indices = mapped_indices
        self.task_name_to_data_names = {
            'sts': ['sts12', 'sts13', 'sts14', 'sts15', 'sts16', 'stsb', 'sickr'],
            # 'clustering': ['tng', 'sep2p', 'brp2p', 'brs2s', 'mrp2p', 'mrs2s', 'rdp2p'],
            'retrieval': ['msmarco', 'arguana', 'fqa', 'nfc', 'scidocs', 'scifact'],
        }
        self.task_name_to_evaluate_fn = {
            'sts': self.evaluate_sts,
            # 'clustering': self.evaluate_clustering,
            'retrieval': self.evaluate_retrieval,
        }

        questions_source_path = os.path.join(config.DATA_DIR, f'questions_train/{self.args.strategy}/with_t={self.args.with_t}/{self.args.layer_source}.jsonl')
        self.questions_source = pd.read_json(questions_source_path, lines=True).to_dict('records')

        questions_target_path = os.path.join(config.DATA_DIR, f'questions/{self.args.strategy}/with_t={self.args.with_t}/{self.args.layer_target}.jsonl')
        self.questions_target = pd.read_json(questions_target_path, lines=True).to_dict('records')

        questions_source2_path = os.path.join(config.DATA_DIR, f'questions/{self.args.strategy}/with_t={self.args.with_t}/{self.args.layer_source}.jsonl')
        self.questions_source2 = pd.read_json(questions_source2_path, lines=True).to_dict('records')

    def evaluate(self):
        return self.task_name_to_evaluate_fn[self.args.task_name]()

    def evaluate_sts(self):
        data_names = self.task_name_to_data_names[self.args.task_name]
        for name in data_names:
            # print(name)

            if name != 'sickr':
                continue

            data_path = os.path.join(config.DATA_DIR, f'sts/{name}/test.jsonl')
            data = pd.read_json(data_path, lines=True).to_dict('records')

            logits_dir = os.path.join(config.EXPERIMENT_DIR, f'logits/{self.args.strategy}/with_t={self.args.with_t}/{self.args.layer_source}/sts/{name}')
            logits = load_np(os.path.join(logits_dir, 'test.npy'))
            logits = torch.from_numpy(logits)

            assert logits.size(0) == 2

            probs = F.sigmoid(logits)
            qa_embs = torch.where(probs > self.args.thr / 10, 1.0, 0.0)

            qa_emb1 = qa_embs[0]
            qa_emb2 = qa_embs[1]

            random.seed(self.args.seed)
            indices_random1 = random.sample(list(range(len(data))), 5)
            data_sampled = [data[idx] for idx in indices_random1]
            qa_emb1_sampled = qa_emb1[indices_random1]
            qa_emb2_sampled = qa_emb2[indices_random1]

            for e1, e2, d in zip(qa_emb1_sampled, qa_emb2_sampled, data_sampled):
                print(f'sentence1: {d['sentence1']}')
                print(f'sentence2: {d['sentence2']}')
                print(f'score: {d['score']}')
                indices_dup = torch.where((e1 > 0.5) & (e2 > 0.5))[0].tolist()
                print(len(indices_dup))
                random.seed(args.seed)
                indices_dup_sampled = random.sample(indices_dup, min(len(indices_dup), 50))
                indices_dup_sampled = sorted(indices_dup_sampled)
                indices_dup_source = [self.questions_source[idx]['idx_original'] for idx in indices_dup_sampled]
                indices_dup_mapped = self.mapped_indices[indices_dup_source]
                indices_dup_mapped_arg_sorted = torch.argsort(indices_dup_mapped).tolist()
                print('yes questions:')
                for idx in indices_dup_mapped_arg_sorted:
                    idx1 = indices_dup_source[idx]
                    idx2 = indices_dup_mapped[idx]
                    if (self.questions_source2[idx1]['score'] >= 0.4) and (self.questions_target[idx2]['score'] >= 0.4):
                        print(f'{idx2}. {self.questions_target[idx2]['question']} ← {idx1}. {self.questions_source2[idx1]['question']}')
                        # print(idx1, self.questions_source2[idx1]['question'], self.questions_source2[idx1]['score'],
                        #       idx2, self.questions_target[idx2]['question'], self.questions_target[idx2]['score'])
                print('*********************')

            # for e1, d in zip(qa_emb1_sampled, data_sampled):
            #     print(e1.sum().item())
            #     print(f'sentence1: {d['sentence1']}')
            #     indices_dup = torch.where(e1 > 0.5)[0].tolist()
            #     random.seed(args.seed)
            #     indices_dup_sampled = random.sample(indices_dup, min(len(indices_dup), 20))
            #     indices_dup_sampled = sorted(indices_dup_sampled)
            #     indices_dup_mapped = self.mapped_indices[[questions_source[idx]['idx_original'] for idx in indices_dup_sampled]].tolist()
            #     print('yes questions:')
            #     for idx1, idx2 in zip(indices_dup_sampled, indices_dup_mapped):
            #         print(questions_source[idx1]['idx_original'], questions_source[idx1]['question'], idx2, questions_target[idx2]['question'])
            #         # print(questions_source[idx1]['idx_original'], questions_source[idx1]['question'])
            #     print('*********************')

    def evaluate_retrieval(self):
        data_names = self.task_name_to_data_names[self.args.task_name]
        for name in data_names:
            # print(name)

            if name != 'msmarco':
                continue

            types = ['corpus', 'queries']

            type_to_embs = {}
            for type in types:
                logits_dir = os.path.join(config.EXPERIMENT_DIR, f'logits/{self.args.strategy}/with_t={self.args.with_t}/{self.args.layer_source}/retrieval/{name}/test')
                logits = load_np(os.path.join(logits_dir, f'{type}.npy'))
                logits = torch.from_numpy(logits)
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

            corpus = pd.read_json(os.path.join(config.DATA_DIR, f'retrieval/{name}/test/corpus.jsonl'), lines=True).to_dict('records')
            queries = pd.read_json(os.path.join(config.DATA_DIR, f'retrieval/{name}/test/queries.jsonl'), lines=True).to_dict('records')
            id_to_idx_corpus = {str(d['id']): i for i, d in enumerate(corpus)}
            random.seed(self.args.seed)
            indices_random1 = random.sample(list(range(len(queries))), 5)

            for idx1 in indices_random1:
                id1 = type_to_ids['queries'][idx1]
                id2 = list(relevant_docs[str(id1)].keys())[0]
                idx2 = id_to_idx_corpus[id2]
                emb1 = type_to_embs['queries'][idx1]
                emb2 = type_to_embs['corpus'][idx2]
                query_sampled = queries[idx1]['text']
                corpus_sampled = corpus[idx2]['text']
                # indices_dup = torch.where((emb1 > 0.5) & (emb2 > 0.5))[0].tolist()  # query is yes, corpus is yes
                # indices_dup = torch.where((emb1 <= 0.5) & (emb2 > 0.5))[0].tolist()  # query is no, corpus is yes
                indices_dup = torch.where((emb1 > 0.5) & (emb2 <= 0.5))[0].tolist()  # query is yes, corpus is no
                print(f'query: {query_sampled}')
                print(f'corpus: {corpus_sampled}')
                print(len(indices_dup))
                random.seed(args.seed)
                # indices_dup_sampled = random.sample(indices_dup, min(len(indices_dup), 100))
                indices_dup_sampled = indices_dup
                indices_dup_sampled = sorted(indices_dup_sampled)
                indices_dup_source = [self.questions_source[idx]['idx_original'] for idx in indices_dup_sampled]
                indices_dup_mapped = self.mapped_indices[indices_dup_source]
                indices_dup_mapped_arg_sorted = torch.argsort(indices_dup_mapped).tolist()
                print('yes questions:')
                for idx in indices_dup_mapped_arg_sorted:
                    idx1 = indices_dup_source[idx]
                    idx2 = indices_dup_mapped[idx]
                    if (self.questions_source2[idx1]['score'] >= 0.4) and (self.questions_target[idx2]['score'] >= 0.4):
                        print(f'{idx2}. {self.questions_target[idx2]['question']} ← {idx1}. {self.questions_source2[idx1]['question']}')
                        # print(idx1, self.questions_source2[idx1]['question'], self.questions_source2[idx1]['score'],
                        #       idx2, self.questions_target[idx2]['question'], self.questions_target[idx2]['score'])
                print('*********************')

            # scores_task = []
            # cl_task = []
            # batch_size = 128
            # n_batches = (len(type_to_ids['queries']) - 1) // batch_size + 1
            # for i in range(n_batches):
            #     query_ids = type_to_ids['queries'][i * batch_size:(i + 1) * batch_size]
            #     query_embs = type_to_embs['queries'][i * batch_size:(i + 1) * batch_size]
            #     sim = F.normalize(query_embs, dim=1) @ F.normalize(type_to_embs['corpus'], dim=1).T
            #     top_k = 10
            #     ranked_indices = None
            #     if name in ['arguana']:
            #         ranked_indices = torch.argsort(sim, dim=1, descending=True)[:, 1:top_k + 1]
            #     else:
            #         ranked_indices = torch.argsort(sim, dim=1, descending=True)[:, :top_k]
            #     for j, indices in enumerate(ranked_indices):
            #         qrels = {str(query_ids[j]): relevant_docs[str(query_ids[j])]}
            #         run = {str(query_ids[j]): {str(type_to_ids['corpus'][idx]): sim[j][idx].item() for idx in indices}}
            #         evaluator = pytrec_eval.RelevanceEvaluator(qrels, {'ndcg_cut.10'})
            #         results = evaluator.evaluate(run)
            #         ndcg = results[str(query_ids[j])]['ndcg_cut_10'] * 100
            #         scores_task.append(ndcg)
            #     cl = (query_embs * type_to_embs['corpus'][ranked_indices[:, 0]]).sum(dim=1).tolist()
            #     cl_task += cl


def main(args):
    args.layer_source = 4
    args.layer_target = 3
    args.thr = 5
    args.seed = 14

    mapped_indices = torch.from_numpy(load_np(os.path.join(config.EXPERIMENT_DIR, f'mapped_indices/{args.strategy}/with_t={args.with_t}/prob/{args.layer_source}→{args.layer_target}.npy')))

    evaluator = Evaluator(args, mapped_indices)
    evaluator.evaluate()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(sys.argv[0], conflict_handler='resolve')
    parser.add_argument('--task_name', type=str, default='sts')
    parser.add_argument('--strategy', type=str, default='+2')
    parser.add_argument('--with_t', action='store_true')
    args = parser.parse_args()
    main(args)

# python -B -m src.case_study --task_name sts
# python -B -m src.case_study --task_name clustering
# python -B -m src.case_study --task_name retrieval

# python -B -m src.case_study --task_name sts --with_t
# python -B -m src.case_study --task_name clustering --with_t
# python -B -m src.case_study --task_name retrieval --with_t

# *********************
# args.layer_source = 4
# args.layer_target = 3
# args.thr = 5
# args.seed = 14

# query: what level is blood pressure too low
# corpus: As long as you are not feeling dizzy or passing out, and have a decent quality of life, it is totally okay to have that level of blood pressure. There are a lot of ânormalâ people walking around with blood pressures of 90/60 on no medication and it is just normal for them. The only time doctors treat low blood pressure is when there are any symptoms, such as dizziness, light-headedness, or the experience of passing out. Any of these could result in a potentially disastrous fall, so if you experience one of these symptoms then you do want to tell your doctor right away.

# Both yes:
# 88. Is the article concerned with enhancing understanding or skills? ← 6518. Is the article likely to be used in academic settings or coursework?
# 88. Is the article concerned with enhancing understanding or skills? ← 3522. Is there a clear intent to explain a concept or process?
# 1542. Does the article discuss physical or anatomical concepts? ← 4266. Is the information presented in a clinical or educational context?
# 1542. Does the article discuss physical or anatomical concepts? ← 6730. Is the information provided related to health or medical conditions?

# query is no, corpus is yes
# 161. Does the article reference accepted standards or recommendations in health? ← 2910. Is there mention of commonly accepted blood pressure thresholds?

# query is yes, corpus is no
# 877. Does the article suggest that a situation is stable? ← 5618. Is there an absence of alarming or unsafe conditions in the description?

# *********************
