import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from src.config import Config
from src.utils import save_np

config = Config()


def main(args):
    model = SentenceTransformer(args.model_name_encoder)
    model = model.to(torch.float16)

    if args.task_name == 'sts':
        data_names = ['sts12', 'sts13', 'sts14', 'sts15', 'sts16', 'stsb', 'sickr']
        for name in data_names:
            print(name)

            data_path = os.path.join(config.DATA_DIR, f'{args.task_name}/{name}/test.jsonl')
            data = pd.read_json(data_path, lines=True).to_dict('records')

            sent1 = [d['sentence1'] for d in data]
            sent2 = [d['sentence2'] for d in data]

            logits1 = model.encode(sent1, convert_to_tensor=True).cpu().numpy()
            logits2 = model.encode(sent2, convert_to_tensor=True).cpu().numpy()

            logits = np.stack([logits1, logits2], axis=0)

            logits_dir = os.path.join(config.EXPERIMENT_DIR, f'logits/angle/{args.task_name}/{name}')
            save_np(logits, logits_dir, 'test.npy')

    elif args.task_name == 'clustering':
        data_names = ['tng', 'sep2p', 'brp2p', 'brs2s', 'mrp2p', 'mrs2s', 'rdp2p']
        for name in data_names:
            print(name)

            logits_dir = os.path.join(config.EXPERIMENT_DIR, f'logits/pretrained/{args.task_name}/{name}')
            if not os.path.isfile(os.path.join(logits_dir, 'test.npy')):
                data_path = os.path.join(config.DATA_DIR, f'{args.task_name}/{name}/test.jsonl')
                data = pd.read_json(data_path, lines=True).to_dict('records')

                logits_all = []
                for d in tqdm(data):
                    sentences = d['sentences']
                    logits = model(sentences, return_logits=True).cpu().numpy()
                    logits_all.append(logits)
                logits_all = np.concat(logits_all, axis=0)
                print(logits_all.shape)

                save_np(logits_all, logits_dir, 'test.npy')

    elif args.task_name == 'retrieval':
        data_names = ['msmarco', 'arguana', 'fqa', 'nfc', 'scidocs', 'scifact']
        for name in data_names:
            print(name)

            logits_dir = os.path.join(config.EXPERIMENT_DIR, f'logits/angle/{args.task_name}/{name}/test')
            types = ['corpus', 'queries']
            for type in types:
                if not os.path.isfile(os.path.join(logits_dir, f'{type}.npy')):
                    data_path = os.path.join(config.DATA_DIR, f'{args.task_name}/{name}/test/{type}.jsonl')
                    data = pd.read_json(data_path, lines=True).to_dict('records')

                    sentences = [d['text'] for d in data]

                    logits = model.encode(sentences, convert_to_tensor=True).cpu().numpy()
                    print(logits.shape)

                    save_np(logits, logits_dir, f'{type}.npy')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(sys.argv[0], conflict_handler='resolve')
    parser.add_argument('--model_name_encoder', type=str, default='WhereIsAI/UAE-Large-V1')
    parser.add_argument('--task_name', type=str, default='sts')
    args = parser.parse_args()
    main(args)

# python -B -m src.calc_logits_angle --task_name sts
# python -B -m src.calc_logits_angle --task_name clustering
# python -B -m src.calc_logits_angle --task_name retrieval
