import argparse
import os
import sys
from collections import defaultdict

import numpy as np

import faiss
from src.config import Config
from src.utils import load_np, save_json, save_np

config = Config()


def clustering(embeddings, n_clusters):
    kmeans = faiss.Kmeans(d=embeddings.shape[1], k=min(embeddings.shape[0], n_clusters), gpu=True, seed=1)
    kmeans.train(embeddings)
    centroids = kmeans.centroids
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(centroids)
    D, I = index.search(embeddings, 1)
    D, I = D[:, 0], I[:, 0]
    indices_D_sorted = np.argsort(D)
    cluster_id_to_indices_sorted = defaultdict(list)
    for idx in indices_D_sorted:
        cluster_id_to_indices_sorted[int(I[idx])].append(int(idx))
    return cluster_id_to_indices_sorted, centroids


def main(args):
    emb_dir = os.path.join(config.EXPERIMENT_DIR, 'embeddings')
    embeddings = load_np(os.path.join(emb_dir, f'{args.cur_layer}.npy'))
    print(embeddings.shape)

    clusters_dir = os.path.join(config.EXPERIMENT_DIR, f'clusters/{args.task_name}')
    centroids_dir = os.path.join(config.EXPERIMENT_DIR, f'centroids/{args.task_name}')
    cluster_id_to_indices_sorted, centroids = clustering(embeddings, args.n_clusters)
    save_json(cluster_id_to_indices_sorted, clusters_dir, f'{args.cur_layer}.json')
    save_np(centroids, centroids_dir, f'{args.cur_layer}.npy')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(sys.argv[0], conflict_handler='resolve')
    parser.add_argument('--cur_layer', type=int, default=0)
    parser.add_argument('--model_name_decoder', type=str, default='gpt-4o-mini')
    parser.add_argument('--model_name_encoder', type=str, default='WhereIsAI/UAE-Large-V1')
    parser.add_argument('--task_name', type=str, default='sts')
    parser.add_argument('--n_clusters', type=int, default=100)
    args = parser.parse_args()
    main(args)

# python -B -m src.clustering_embeddings
# python -B -m src.clustering_embeddings --task_name medi2 --n_clusters 5000
