import argparse
import os
import sys
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics import pairwise_distances
from tqdm import tqdm

from src.clustering_embeddings import clustering
from src.config import Config
from src.utils import batch_processing, format_qa_prompt, get_req, load_json, load_np, parse_response_post, save_json, save_np

N_QUESTIONS = 10
config = Config()
load_dotenv()


def main(args):
    '''
    sentences_path = os.path.join(config.DATA_DIR, 'sentences/medi2.csv')
    sentences = pd.read_csv(sentences_path, header=None)[0].to_list()
    sentences = list(map(lambda s: str(s), sentences))

    # 1. encoding sentences
    embeddings_dir = os.path.join(config.EXPERIMENT_DIR, 'embeddings')
    # if not os.path.isfile(os.path.join(embeddings_dir, 'sentences.npy')):
    #     model = SentenceTransformer(args.model_name_encoder)
    #     embeddings = model.encode(sentences)
    #     save_np(embeddings, embeddings_dir, 'sentences.npy')
    embeddings = load_np(os.path.join(embeddings_dir, 'sentences.npy'))
    '''

    # 2. clustering embeddings
    indices_dir = os.path.join(config.EXPERIMENT_DIR, 'indices')
    centroids_dir = os.path.join(config.EXPERIMENT_DIR, 'centroids')
    # if not os.path.isfile(os.path.join(indices_dir, f'{args.cur_layer}.json')):
    #     cluster_id_to_indices_sorted, centroids = clustering(embeddings, args.n_clusters)
    #     save_json(cluster_id_to_indices_sorted, indices_dir, f'{args.cur_layer}.json')
    #     save_np(centroids, centroids_dir, f'{args.cur_layer}.npy')
    cluster_id_to_indices_sorted = load_json(os.path.join(indices_dir, f'{args.cur_layer}.json'))
    centroids = load_np(os.path.join(centroids_dir, f'{args.cur_layer}.npy'))
    dist_matrix = pairwise_distances(centroids, metric='euclidean')
    rank_matrix = np.argsort(dist_matrix, axis=1)[:, 1:]
    n_clusters = len(cluster_id_to_indices_sorted)

    # 5. generating training data
    questions_dir = os.path.join(config.DATA_DIR, f'questions/{args.strategy}/with_t={args.with_t}')
    question_info = pd.read_json(os.path.join(questions_dir, f'{args.cur_layer}.jsonl'), lines=True).to_dict('records')
    questions = [[] for _ in range(n_clusters)]
    for l in question_info:
        questions[l['cluster_id']].append(l['question'])

    idx_in_original = [[] for _ in range(n_clusters)]
    for i, l in enumerate(question_info):
        idx_in_original[l['cluster_id']].append(i)
    idx_in_original = list(chain.from_iterable(idx_in_original))
    questions_train = list(chain.from_iterable(questions))
    questions_info_train = [{'idx_original': idx, 'question': question} for idx, question in zip(idx_in_original, questions_train)]
    questions_train_dir = os.path.join(config.DATA_DIR, f'questions_train/{args.strategy}/with_t={args.with_t}')
    Path(questions_train_dir).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(questions_info_train).to_json(os.path.join(questions_train_dir, f'{args.cur_layer}.jsonl'), force_ascii=False, lines=True, orient='records')

    '''
    pos_neg_dir = os.path.join(config.DATA_DIR, f'pos_neg_train/{args.strategy}/with_t={args.with_t}')
    Path(pos_neg_dir).mkdir(parents=True, exist_ok=True)
    if not os.path.isfile(os.path.join(pos_neg_dir, f'{args.cur_layer}.jsonl')):
        rng = np.random.default_rng(1)
        pos_neg = []
        for id in tqdm(range(n_clusters)):
            if len(questions[id]) > 0:
                candidates_pos = cluster_id_to_indices_sorted[str(id)]
                candidates_hard = list(chain.from_iterable([list(cluster_id_to_indices_sorted[str(id_hard)]) for id_hard in rank_matrix[id][:args.n_clusters_hard]]))
                candidates_easy = list(chain.from_iterable([list(cluster_id_to_indices_sorted[str(id_easy)]) for id_easy in rank_matrix[id][args.n_clusters_hard:]]))
                indices_pos = rng.choice(np.array(candidates_pos), min(len(candidates_pos), args.n_sent_pos), replace=False).tolist()
                indices_hard = rng.choice(np.array(candidates_hard), min(len(candidates_hard), args.n_sent_hard), replace=False).tolist()
                indices_easy = rng.choice(np.array(candidates_easy), min(len(candidates_easy), args.n_sent_easy), replace=False).tolist()
                indices_neg = indices_hard + indices_easy
                pos_neg.append({
                    'pos': indices_pos,
                    'neg': indices_neg,
                })
            else:
                pos_neg.append({
                    'pos': [],
                    'neg': [],
                })
        pd.DataFrame(pos_neg).to_json(os.path.join(pos_neg_dir, f'{args.cur_layer}.jsonl'), force_ascii=False, lines=True, orient='records')
    pos_neg = pd.read_json(os.path.join(pos_neg_dir, f'{args.cur_layer}.jsonl'), lines=True).to_dict('records')
    pos_neg_pairs = [(l['pos'], l['neg']) for l in pos_neg]

    batches_dir = os.path.join(config.DATA_DIR, f'batches_train/{args.strategy}/with_t={args.with_t}/{args.cur_layer}')
    Path(batches_dir).mkdir(parents=True, exist_ok=True)
    n_batches = (len(pos_neg_pairs) - 1) // args.batch_size + 1
    for batch_idx in tqdm(range(n_batches)):
        if not os.path.isfile(os.path.join(batches_dir, f'{batch_idx}.jsonl')):
            questions_batch = questions[batch_idx * args.batch_size:(batch_idx + 1) * args.batch_size]
            pos_neg_pairs_batch = pos_neg_pairs[batch_idx * args.batch_size:(batch_idx + 1) * args.batch_size]
            batch = []
            for i, (q, (indices_pos, indices_neg)) in enumerate(zip(questions_batch, pos_neg_pairs_batch)):
                if len(q) > 0:
                    sent_pos = [sentences[idx][:args.max_sample_length] for idx in indices_pos]
                    sent_neg = [sentences[idx][:args.max_sample_length] for idx in indices_neg]
                    for j, sentence in enumerate(sent_pos + sent_neg):
                        prompt = format_qa_prompt(sentence, q)
                        req = get_req(f'{i}-{j}', args.model_name_decoder, prompt)
                        batch.append(req)
            pd.DataFrame(batch).to_json(os.path.join(batches_dir, f'{batch_idx}.jsonl'), force_ascii=False, lines=True, orient='records')

    outputs_dir = os.path.join(config.DATA_DIR, f'outputs_train/{args.strategy}/with_t={args.with_t}/{args.cur_layer}')
    Path(outputs_dir).mkdir(parents=True, exist_ok=True)
    for batch_idx in range(n_batches):
        content_path = os.path.join(outputs_dir, f'{batch_idx}.jsonl')
        if not os.path.isfile(content_path):
            print(f'Batch #{batch_idx} is processed now ...')
            batch_processing(args, os.path.join(batches_dir, f'{batch_idx}.jsonl'), content_path)

    train_dir = os.path.join(config.DATA_DIR, f'train/{args.strategy}/with_t={args.with_t}')
    Path(train_dir).mkdir(parents=True, exist_ok=True)
    train_data = []
    for batch_idx in range(n_batches):
        content_path = os.path.join(outputs_dir, f'{batch_idx}.jsonl')
        content = pd.read_json(content_path, lines=True).to_dict('records')
        questions_batch = questions[batch_idx * args.batch_size:(batch_idx + 1) * args.batch_size]
        pos_neg_pairs_batch = pos_neg_pairs[batch_idx * args.batch_size:(batch_idx + 1) * args.batch_size]
        idx = 0
        for i, (q, (indices_pos, indices_neg)) in enumerate(zip(questions_batch, pos_neg_pairs_batch)):
            if len(q) == 0:
                idx += len(indices_pos) + len(indices_neg)
                continue
            answers = [[] for _ in range(len(q))]
            for j in range(len(indices_pos)):
                c = content[idx]
                res = c['response']['body']['choices'][0]['message']['content']
                ans = parse_response_post(res)[:len(q)]
                if len(ans) < len(q):
                    ans += ['yes'] * (len(q) - len(ans))
                for k, a in enumerate(ans):
                    answers[k].append(1 if 'yes' in a else 0)
                idx += 1
            for j in range(len(indices_neg)):
                c = content[idx]
                res = c['response']['body']['choices'][0]['message']['content']
                ans = parse_response_post(res)[:len(q)]
                if len(ans) < len(q):
                    ans += ['no'] * (len(q) - len(ans))
                for k, a in enumerate(ans):
                    answers[k].append(1 if 'yes' in a else 0)
                idx += 1
            for ans in answers:
                train_data.append({
                    'sent_indices': indices_pos + indices_neg,
                    'answers': ans,
                })
    pd.DataFrame(train_data).to_json(os.path.join(train_dir, f'{args.cur_layer}.jsonl'), force_ascii=False, lines=True, orient='records')
    '''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(sys.argv[0], conflict_handler='resolve')
    parser.add_argument('--cur_layer', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=500)
    parser.add_argument('--max_sample_length', type=int, default=10000)
    parser.add_argument('--model_name_decoder', type=str, default='gpt-4o-mini')
    parser.add_argument('--model_name_encoder', type=str, default='WhereIsAI/UAE-Large-V1')
    parser.add_argument('--n_clusters', type=int, default=5000)
    parser.add_argument('--n_clusters_hard', type=int, default=5)
    parser.add_argument('--n_sent_pos', type=int, default=50)
    parser.add_argument('--n_sent_hard', type=int, default=30)
    parser.add_argument('--n_sent_easy', type=int, default=20)
    parser.add_argument('--strategy', type=str, default='+2')
    parser.add_argument('--with_t', action='store_true')
    args = parser.parse_args()
    main(args)

# python -B -m src.prepare_train_data
# python -B -m src.prepare_train_data --cur_layer 1
# python -B -m src.prepare_train_data --cur_layer 2
# python -B -m src.prepare_train_data --cur_layer 3
# python -B -m src.prepare_train_data --cur_layer 4

# python -B -m src.prepare_train_data --strategy *2
# python -B -m src.prepare_train_data --cur_layer 1 --strategy *2
# python -B -m src.prepare_train_data --cur_layer 2 --strategy *2
# python -B -m src.prepare_train_data --cur_layer 3 --strategy *2
# python -B -m src.prepare_train_data --cur_layer 4 --strategy *2

# python -B -m src.prepare_train_data --with_t
# python -B -m src.prepare_train_data --cur_layer 1 --with_t
# python -B -m src.prepare_train_data --cur_layer 2 --with_t
# python -B -m src.prepare_train_data --cur_layer 3 --with_t
# python -B -m src.prepare_train_data --cur_layer 4 --with_t
