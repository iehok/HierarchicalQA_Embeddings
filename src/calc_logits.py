import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from src.config import Config
from src.models import MultiTaskClassifier
from src.utils import save_np

config = Config()


def main(args):
    layer_range = list(range(0, 5))

    for l in layer_range:
        print(l)

        train_dir = os.path.join(config.DATA_DIR, f'train/{args.strategy}/with_t={args.with_t}')
        train_data = pd.read_json(os.path.join(train_dir, f'{l}.jsonl'), lines=True).to_dict('records')

        transformer = SentenceTransformer(args.model_name_encoder)
        transformer = transformer.to(torch.float16)
        hidden_size = transformer.get_sentence_embedding_dimension()

        model_dir = os.path.join(config.EXPERIMENT_DIR, f'models/{args.strategy}/with_t={args.with_t}/{l}')
        head = MultiTaskClassifier(len(train_data), hidden_size)
        head.load_state_dict(torch.load(os.path.join(model_dir, 'checkpoint.pt'), map_location='cuda'), strict=False)
        head = head.to(torch.float16)

        if args.task_name == 'sts':
            data_names = ['sts12', 'sts13', 'sts14', 'sts15', 'sts16', 'stsb', 'sickr']
            for name in data_names:
                print(name)

                data_path = os.path.join(config.DATA_DIR, f'{args.task_name}/{name}/test.jsonl')
                data = pd.read_json(data_path, lines=True).to_dict('records')

                sent1 = [d['sentence1'] for d in data]
                sent2 = [d['sentence2'] for d in data]

                emb1 = transformer.encode(sent1, convert_to_tensor=True)
                emb2 = transformer.encode(sent2, convert_to_tensor=True)

                logits1 = head.forward_eval(emb1, return_logits=True).cpu().numpy()
                logits2 = head.forward_eval(emb2, return_logits=True).cpu().numpy()

                logits = np.stack([logits1, logits2], axis=0)

                logits_dir = os.path.join(config.EXPERIMENT_DIR, f'logits/{args.strategy}/with_t={args.with_t}/{l}/{args.task_name}/{name}')
                save_np(logits, logits_dir, 'test.npy')

        elif args.task_name == 'clustering':
            data_names = ['tng', 'sep2p', 'brp2p', 'brs2s', 'mrp2p', 'mrs2s', 'rdp2p']
            for name in data_names:
                print(name)

                logits_dir = os.path.join(config.EXPERIMENT_DIR, f'logits/{args.strategy}/with_t={args.with_t}/{l}/{args.task_name}/{name}')
                if not os.path.isfile(os.path.join(logits_dir, 'test.npy')):
                    data_path = os.path.join(config.DATA_DIR, f'{args.task_name}/{name}/test.jsonl')
                    data = pd.read_json(data_path, lines=True).to_dict('records')

                    logits_all = []
                    for d in tqdm(data):
                        sentences = d['sentences']
                        print(len(sentences))
                        emb = transformer.encode(sentences, convert_to_tensor=True)
                        logits = head.forward_eval(emb, return_logits=True).cpu().numpy()
                        logits_all.append(logits)
                    logits_all = np.concat(logits_all, axis=0)
                    print(logits_all.shape)

                    save_np(logits_all, logits_dir, 'test.npy')

        elif args.task_name == 'retrieval':
            data_names = ['msmarco', 'arguana', 'fqa', 'nfc', 'scidocs', 'scifact']
            for name in data_names:
                print(name)

                logits_dir = os.path.join(config.EXPERIMENT_DIR, f'logits/{args.strategy}/with_t={args.with_t}/{l}/{args.task_name}/{name}/test')
                types = ['corpus', 'queries']
                for type in types:
                    if not os.path.isfile(os.path.join(logits_dir, f'{type}.npy')):
                        data_path = os.path.join(config.DATA_DIR, f'{args.task_name}/{name}/test/{type}.jsonl')
                        data = pd.read_json(data_path, lines=True).to_dict('records')

                        sentences = [d['text'] for d in data]

                        emb = transformer.encode(sentences, convert_to_tensor=True)

                        logits = head.forward_eval(emb, return_logits=True).cpu().numpy()
                        print(logits.shape)

                        save_np(logits, logits_dir, f'{type}.npy')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(sys.argv[0], conflict_handler='resolve')
    parser.add_argument('--model_name_encoder', type=str, default='WhereIsAI/UAE-Large-V1')
    parser.add_argument('--task_name', type=str, default='sts')
    parser.add_argument('--strategy', type=str, default='+2')
    parser.add_argument('--with_t', action='store_true')
    args = parser.parse_args()
    main(args)

# python -B -m src.calc_logits --task_name sts
# python -B -m src.calc_logits --task_name clustering
# python -B -m src.calc_logits --task_name retrieval

# python -B -m src.calc_logits --task_name sts --with_t
# python -B -m src.calc_logits --task_name clustering --with_t
# python -B -m src.calc_logits --task_name retrieval --with_t
