import argparse
import os
import sys
from collections import defaultdict

import numpy as np
from tqdm import tqdm

from src.clustering_embeddings import clustering
from src.config import Config
from src.utils import load_np, save_json, save_np

config = Config()


def main(args):
    embeddings_dir = os.path.join(config.EXPERIMENT_DIR, 'embeddings')
    embeddings = load_np(os.path.join(embeddings_dir, 'sentences.npy'))
    print(embeddings.shape)

    indices_dir = os.path.join(config.EXPERIMENT_DIR, 'indices')
    clusters_dir = os.path.join(config.EXPERIMENT_DIR, 'clusters')
    centroids_dir = os.path.join(config.EXPERIMENT_DIR, 'centroids')

    layer_to_cluster_id_to_indices = {}
    for i in range(args.n_layers):
        l = i + 1
        cluster_id_to_indices_cur = {}
        cluster_id_to_cluster_id = defaultdict(list)
        centroids_cur = []
        if l == 1:
            cluster_id_to_indices_cur, centroids_cur = clustering(embeddings, args.k1)
        else:
            cluster_id_to_indices_pre = layer_to_cluster_id_to_indices[l - 1]
            n_clusters_pre = len(cluster_id_to_indices_pre)
            for id in tqdm(range(n_clusters_pre)):
                indices = cluster_id_to_indices_pre[id]
                embeddings_cluster = embeddings[indices]
                cluster_id_to_indices_cluster, centroids_cluster = clustering(embeddings_cluster, args.k)
                n_clusters_cluster = len(cluster_id_to_indices_cluster)
                n_clusters_cur = len(cluster_id_to_indices_cur)
                for id_cluster in range(n_clusters_cluster):
                    id_cur = n_clusters_cur + id_cluster
                    cluster_id_to_indices_cur[id_cur] = [indices[idx_cluster] for idx_cluster in cluster_id_to_indices_cluster[id_cluster]]
                    cluster_id_to_cluster_id[id].append(id_cur)
                centroids_cur.append(centroids_cluster)
            centroids_cur = np.concat(centroids_cur, axis=0)
            save_json(cluster_id_to_cluster_id, clusters_dir, f'{l}.json')
        layer_to_cluster_id_to_indices[l] = cluster_id_to_indices_cur
        save_json(cluster_id_to_indices_cur, indices_dir, f'{l}.json')
        save_np(centroids_cur, centroids_dir, f'{l}.npy')
        print(centroids_cur.shape)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(sys.argv[0], conflict_handler='resolve')
    parser.add_argument('--model_name_decoder', type=str, default='gpt-4o-mini')
    parser.add_argument('--model_name_encoder', type=str, default='WhereIsAI/UAE-Large-V1')
    parser.add_argument('--k1', type=int, default=40)
    parser.add_argument('--k', type=int, default=5)
    parser.add_argument('--n_layers', type=int, default=4)
    args = parser.parse_args()
    main(args)

# python -B -m src.recursive_clustering
