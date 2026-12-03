import argparse
import os
import sys
from collections import defaultdict
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics import pairwise_distances
from tqdm import tqdm

from src.clustering_embeddings import clustering
from src.config import Config
from src.utils import batch_processing, format_cqg_prompt, format_qa_prompt, get_req, load_json, load_np, parse_response_cqg, parse_response_post, save_json, save_np

N_QUESTIONS = 10
config = Config()
load_dotenv()


def main(args):
    params = config.strategy_to_layer_to_params[args.strategy][args.cur_layer]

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

    # 3. making batches
    pos_neg_dir = os.path.join(config.DATA_DIR, f'pos_neg_cqg/{args.strategy}')
    Path(pos_neg_dir).mkdir(parents=True, exist_ok=True)
    if not os.path.isfile(os.path.join(pos_neg_dir, f'{args.cur_layer}.jsonl')):
        rng = np.random.default_rng(1)
        pos_neg = []
        for id in tqdm(range(n_clusters)):
            candidates_pos = cluster_id_to_indices_sorted[str(id)]
            candidates_hard = list(chain.from_iterable([list(cluster_id_to_indices_sorted[str(id_hard)]) for id_hard in rank_matrix[id][:params['n_clusters_hard']]]))
            candidates_easy = list(chain.from_iterable([list(cluster_id_to_indices_sorted[str(id_easy)]) for id_easy in rank_matrix[id][params['n_clusters_hard']:]]))
            indices_pos = rng.choice(np.array(candidates_pos), min(len(candidates_pos), params['n_samples_pos']), replace=False).tolist()
            indices_hard = rng.choice(np.array(candidates_hard), min(len(candidates_hard), params['n_samples_hard']), replace=False).tolist()
            indices_easy = rng.choice(np.array(candidates_easy), min(len(candidates_easy), params['n_samples_easy']), replace=False).tolist()
            indices_neg = indices_hard + indices_easy
            pos_neg.append({
                'pos': indices_pos,
                'neg': indices_neg,
            })
        pd.DataFrame(pos_neg).to_json(os.path.join(pos_neg_dir, f'{args.cur_layer}.jsonl'), force_ascii=False, lines=True, orient='records')
    pos_neg = pd.read_json(os.path.join(pos_neg_dir, f'{args.cur_layer}.jsonl'), lines=True).to_dict('records')
    pos_neg_pairs = [(l['pos'], l['neg']) for l in pos_neg]

    n_batches = (n_clusters - 1) // args.batch_size_cqg + 1
    batches_dir = os.path.join(config.DATA_DIR, f'batches_cqg/{args.strategy}/{args.cur_layer}')
    Path(batches_dir).mkdir(parents=True, exist_ok=True)
    for batch_idx in range(n_batches):
        pos_neg_pairs_batch = pos_neg_pairs[batch_idx * args.batch_size_cqg:(batch_idx + 1) * args.batch_size_cqg]
        batch = []
        for i, (indices_pos, indices_neg) in enumerate(pos_neg_pairs_batch):
            samples_pos = [sentences[idx][:args.max_sample_length] for idx in indices_pos]
            samples_neg = [sentences[idx][:args.max_sample_length] for idx in indices_neg]
            prompt = format_cqg_prompt(samples_pos, samples_neg)
            req = get_req(f'{i}', args.model_name_decoder, prompt)
            batch.append(req)
        pd.DataFrame(batch).to_json(os.path.join(batches_dir, f'{batch_idx}.jsonl'), force_ascii=False, lines=True, orient='records')

    # 4. generating questions
    outputs_dir = os.path.join(config.DATA_DIR, f'outputs_cqg/{args.strategy}/{args.cur_layer}')
    Path(outputs_dir).mkdir(parents=True, exist_ok=True)
    for batch_idx in range(n_batches):
        content_path = os.path.join(outputs_dir, f'{batch_idx}.jsonl')
        if not os.path.isfile(content_path):
            print(f'Batch #{batch_idx} is processed now ...')
            batch_processing(args, os.path.join(batches_dir, f'{batch_idx}.jsonl'), content_path)

    # 5. post processings
    questions = []
    for batch_idx in range(n_batches):
        content_path = os.path.join(outputs_dir, f'{batch_idx}.jsonl')
        content = pd.read_json(content_path, lines=True).to_dict('records')
        for c in content:
            res = c['response']['body']['choices'][0]['message']['content']
            q = parse_response_cqg(res)
            if len(q) != N_QUESTIONS:
                print(res)
            questions.append(q)

    pos_neg_dir = os.path.join(config.DATA_DIR, f'pos_neg_post/{args.strategy}')
    Path(pos_neg_dir).mkdir(parents=True, exist_ok=True)
    if not os.path.isfile(os.path.join(pos_neg_dir, f'{args.cur_layer}.jsonl')):
        rng = np.random.default_rng(1)
        pos_neg = []
        for id in tqdm(range(n_clusters)):
            candidates_pos = cluster_id_to_indices_sorted[str(id)]
            candidates_hard = list(chain.from_iterable([list(cluster_id_to_indices_sorted[str(id_hard)]) for id_hard in rank_matrix[id][:params['n_clusters_hard']]]))
            candidates_easy = list(chain.from_iterable([list(cluster_id_to_indices_sorted[str(id_easy)]) for id_easy in rank_matrix[id][params['n_clusters_hard']:]]))
            indices_pos = rng.choice(np.array(candidates_pos), min(len(candidates_pos), params['n_probes_pos']), replace=False).tolist()
            indices_hard = rng.choice(np.array(candidates_hard), min(len(candidates_hard), params['n_probes_hard']), replace=False).tolist()
            indices_easy = rng.choice(np.array(candidates_easy), min(len(candidates_easy), params['n_probes_easy']), replace=False).tolist()
            indices_neg = indices_hard + indices_easy
            pos_neg.append({
                'pos': indices_pos,
                'neg': indices_neg,
            })
        pd.DataFrame(pos_neg).to_json(os.path.join(pos_neg_dir, f'{args.cur_layer}.jsonl'), force_ascii=False, lines=True, orient='records')
    pos_neg = pd.read_json(os.path.join(pos_neg_dir, f'{args.cur_layer}.jsonl'), lines=True).to_dict('records')
    pos_neg_pairs = [(l['pos'], l['neg']) for l in pos_neg]

    n_batches = (n_clusters - 1) // args.batch_size_post + 1
    batches_dir = os.path.join(config.DATA_DIR, f'batches_post/{args.strategy}/{args.cur_layer}')
    Path(batches_dir).mkdir(parents=True, exist_ok=True)
    for batch_idx in range(n_batches):
        questions_batch = questions[batch_idx * args.batch_size_post:(batch_idx + 1) * args.batch_size_post]
        pos_neg_pairs_batch = pos_neg_pairs[batch_idx * args.batch_size_post:(batch_idx + 1) * args.batch_size_post]
        batch = []
        for i, (q, (indices_pos, indices_neg)) in enumerate(zip(questions_batch, pos_neg_pairs_batch)):
            probes_pos = [sentences[idx][:args.max_sample_length] for idx in indices_pos]
            probes_neg = [sentences[idx][:args.max_sample_length] for idx in indices_neg]
            for j, sentence in enumerate(probes_pos + probes_neg):
                prompt = format_qa_prompt(sentence, q)
                req = get_req(f'{i}-{j}', args.model_name_decoder, prompt)
                batch.append(req)
        pd.DataFrame(batch).to_json(os.path.join(batches_dir, f'{batch_idx}.jsonl'), force_ascii=False, lines=True, orient='records')

    outputs_dir = os.path.join(config.DATA_DIR, f'outputs_post/{args.strategy}/{args.cur_layer}')
    Path(outputs_dir).mkdir(parents=True, exist_ok=True)
    for batch_idx in range(n_batches):
        content_path = os.path.join(outputs_dir, f'{batch_idx}.jsonl')
        if not os.path.isfile(content_path):
            print(f'Batch #{batch_idx} is processed now ...')
            batch_processing(args, os.path.join(batches_dir, f'{batch_idx}.jsonl'), content_path)

    scores = []
    for batch_idx in range(n_batches):
        pos_neg_pairs_batch = pos_neg_pairs[batch_idx * args.batch_size_post:(batch_idx + 1) * args.batch_size_post]
        content_path = os.path.join(outputs_dir, f'{batch_idx}.jsonl')
        content = pd.read_json(content_path, lines=True).to_dict('records')
        idx = 0
        for i, (indices_pos, indices_neg) in enumerate(pos_neg_pairs_batch):
            n_yes_in_pos = np.zeros((1, N_QUESTIONS))
            n_yes_in_neg = np.zeros((1, N_QUESTIONS))
            for j in range(len(indices_pos)):
                c = content[idx]
                res = c['response']['body']['choices'][0]['message']['content']
                ans = parse_response_post(res)[:N_QUESTIONS]
                if len(ans) < N_QUESTIONS:
                    ans += ['yes'] * (len(q) - len(ans))
                for k, a in enumerate(ans):
                    if 'yes' in a:
                        n_yes_in_pos[0][k] += 1
                idx += 1
            for j in range(len(indices_neg)):
                c = content[idx]
                res = c['response']['body']['choices'][0]['message']['content']
                ans = parse_response_post(res)[:N_QUESTIONS]
                if len(ans) < N_QUESTIONS:
                    ans += ['no'] * (len(q) - len(ans))
                for k, a in enumerate(ans):
                    if 'yes' in a:
                        n_yes_in_neg[0][k] += 1
                idx += 1
            scores.append(n_yes_in_pos / len(pos_neg_pairs_batch[i][0]) - n_yes_in_neg / len(pos_neg_pairs_batch[i][1]))
    scores = np.concat(scores, axis=0)

    questions_flatten = list(chain.from_iterable(questions))
    scores_flatten = torch.from_numpy(scores.flatten())
    embeddings_dir = os.path.join(config.EXPERIMENT_DIR, f'embeddings/questions/{args.strategy}')
    if not os.path.isfile(os.path.join(embeddings_dir, f'{args.cur_layer}.npy')):
        model = SentenceTransformer(args.model_name_encoder)
        embeddings = model.encode(questions_flatten)
        save_np(embeddings, embeddings_dir, f'{args.cur_layer}.npy')
    embeddings = load_np(os.path.join(embeddings_dir, f'{args.cur_layer}.npy'))
    embeddings = torch.from_numpy(embeddings).to('cuda')
    embeddings_normalized = F.normalize(embeddings, dim=1)

    selected_indices = []
    for i in tqdm(range(n_clusters)):
        sorted_indices = torch.argsort(torch.from_numpy(scores[i]), descending=True, stable=True)
        embeddings_i = embeddings_normalized[i * N_QUESTIONS:(i + 1) * N_QUESTIONS]
        embeddings_i_sorted = embeddings_i[sorted_indices]
        keep = torch.ones(N_QUESTIONS, dtype=torch.bool)
        for j in range(N_QUESTIONS):
            if not keep[j]:
                continue
            idx = torch.nonzero(keep[j + 1:]).flatten() + j + 1
            if len(idx) == 0:
                continue
            sim = (embeddings_i_sorted[idx] @ embeddings_i_sorted[j]).cpu()
            dup = idx[sim > params['theta']]
            keep[dup] = False
        if args.with_t:
            selected_indices.append(sorted_indices[torch.nonzero(keep).flatten()[:params['t']]] + i * N_QUESTIONS)
        else:
            selected_indices.append(sorted_indices[torch.nonzero(keep).flatten()] + i * N_QUESTIONS)
    selected_indices = torch.cat(selected_indices, dim=0)

    scores_selected = scores_flatten[selected_indices]
    sorted_indices = torch.argsort(scores_selected, descending=True, stable=True)
    embeddings_selected = embeddings_normalized[selected_indices]
    embeddings_sorted = embeddings_selected[sorted_indices]

    mapped_indices = torch.arange(len(sorted_indices))
    for i in tqdm(range(len(sorted_indices))):
        if mapped_indices[i] != i:
            continue
        idx = torch.where(mapped_indices[i + 1:] == torch.arange(len(mapped_indices[i + 1:])) + i + 1)[0] + i + 1
        if len(idx) == 0:
            continue
        sim = (embeddings_sorted[idx] @ embeddings_sorted[i]).cpu()
        dup = idx[sim > params['theta']]
        mapped_indices[dup] = i
    mapped_indices = mapped_indices.tolist()

    idx_to_mapped_indices = defaultdict(list)
    for i, idx in enumerate(mapped_indices):
        idx_to_mapped_indices[idx].append(i)

    questions_dir = os.path.join(config.DATA_DIR, f'questions/{args.strategy}/with_t={args.with_t}')
    Path(questions_dir).mkdir(parents=True, exist_ok=True)
    question_info = []
    for idx, mapped_indices in idx_to_mapped_indices.items():
        question_info.append({
            'question': questions_flatten[selected_indices[sorted_indices[idx]].item()],
            'cluster_id': selected_indices[sorted_indices[idx]].item() // N_QUESTIONS,
            'index': selected_indices[sorted_indices[idx]].item(),
            'score': scores_flatten[selected_indices[sorted_indices[idx]].item()].item(),
            'mapped_questions': [questions_flatten[selected_indices[sorted_indices[mapped_idx]].item()] for mapped_idx in mapped_indices[1:]],
            'mapped_cluster_ids': [selected_indices[sorted_indices[mapped_idx]].item() // N_QUESTIONS for mapped_idx in mapped_indices[1:]],
            'mapped_indices': [selected_indices[sorted_indices[mapped_idx]].item() for mapped_idx in mapped_indices[1:]],
        })
    pd.DataFrame(question_info).to_json(os.path.join(questions_dir, f'{args.cur_layer}.jsonl'), force_ascii=False, lines=True, orient='records')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(sys.argv[0], conflict_handler='resolve')
    parser.add_argument('--cur_layer', type=int, default=0)
    parser.add_argument('--batch_size_cqg', type=int, default=1000)
    parser.add_argument('--batch_size_post', type=int, default=1000)
    parser.add_argument('--max_sample_length', type=int, default=10000)
    parser.add_argument('--model_name_decoder', type=str, default='gpt-4o-mini')
    parser.add_argument('--model_name_encoder', type=str, default='WhereIsAI/UAE-Large-V1')
    parser.add_argument('--strategy', type=str, default='+2')
    parser.add_argument('--with_t', action='store_true')
    args = parser.parse_args()
    main(args)

# python -B -m src.generate_questions
# python -B -m src.generate_questions --cur_layer 1
# python -B -m src.generate_questions --cur_layer 2
# python -B -m src.generate_questions --cur_layer 3
# python -B -m src.generate_questions --cur_layer 4

# python -B -m src.generate_questions --strategy *2
# python -B -m src.generate_questions --cur_layer 1 --strategy *2
# python -B -m src.generate_questions --cur_layer 2 --strategy *2
# python -B -m src.generate_questions --cur_layer 3 --strategy *2
# python -B -m src.generate_questions --cur_layer 4 --strategy *2

# python -B -m src.generate_questions --with_t
# python -B -m src.generate_questions --cur_layer 1 --with_t
# python -B -m src.generate_questions --cur_layer 2 --with_t
# python -B -m src.generate_questions --cur_layer 3 --with_t
# python -B -m src.generate_questions --cur_layer 4 --with_t
