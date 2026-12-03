import argparse
import os
import sys

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from src.config import Config
from src.utils import load_np, save_np

config = Config()


def main(args):
    sentences_path = os.path.join(config.DATA_DIR, 'sentences/medi2.csv')
    sentences = pd.read_csv(sentences_path, header=None)[0].to_list()
    sentences = list(map(lambda s: str(s), sentences))

    model = SentenceTransformer(args.model_name_encoder)

    batch_size = 256
    n_batches = (len(sentences) - 1) // batch_size + 1
    embeddings = []
    for i in tqdm(range(n_batches)):
        batch = sentences[i * batch_size:(i + 1) * batch_size]
        batch = list(map(lambda x: str(x), batch))
        embs = model.encode(batch)
        embeddings.append(embs)

    embeddings = np.concat(embeddings, axis=0)
    embeddings_dir = os.path.join(config.EXPERIMENT_DIR, 'embeddings')
    save_np(embeddings, embeddings_dir, f'{args.cur_layer}.npy')

    embeddings = load_np(os.path.join(embeddings_dir, f'{args.cur_layer}.npy'))
    print(embeddings.shape)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(sys.argv[0], conflict_handler='resolve')
    parser.add_argument('--cur_layer', type=int, default=0)
    parser.add_argument('--model_name_encoder', type=str, default='WhereIsAI/UAE-Large-V1')
    args = parser.parse_args()
    main(args)

# python -B -m src.encode_medi2
