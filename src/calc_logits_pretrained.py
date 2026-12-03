import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from torch import nn
from tqdm import tqdm

from src.config import Config
from src.models import MultiTaskClassifier
from src.utils import load_json, save_np

config = Config()


class MultiTaskClassifier(nn.Module):
    # https://github.com/dukesun99/CQG-MBQA/blob/main/framework/mbqa_model.py
    def __init__(self, num_labels=10000, backbone='WhereIsAI/UAE-Large-V1'):
        super(MultiTaskClassifier, self).__init__()
        self.transformer = SentenceTransformer(backbone)
        self.hidden_size = self.transformer.get_embedding_dimension()
        self.classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.hidden_size, 8),
                nn.ReLU(),
                nn.Linear(8, 1)
            ) for _ in range(num_labels)
        ]).to('cuda')

    def forward(self, texts, thr=0.5, return_logits=False):
        with torch.no_grad():
            embeddings = self.transformer.encode(texts, convert_to_tensor=True)
            logits = [classifier(embeddings) for classifier in self.classifiers]
            logits = torch.cat(logits, dim=1)
            probs = F.sigmoid(logits)
            qa_embs = torch.where(probs > thr, 1.0, 0.0)
            return logits if return_logits else qa_embs


def main(args):
    model_dir = os.path.join(config.EXPERIMENT_DIR, 'models/pretrained')

    questions = load_json(os.path.join(model_dir, 'questions.json'))

    model = MultiTaskClassifier(num_labels=len(questions), backbone=args.model_name_encoder)
    model.load_state_dict(torch.load(os.path.join(model_dir, 'multi_task_classifier_uae_3000000.pt'), map_location='cuda'), strict=False)
    model = model.to(torch.float16)

    if args.task_name == 'sts':
        data_names = ['sts12', 'sts13', 'sts14', 'sts15', 'sts16', 'stsb', 'sickr']
        for name in data_names:
            print(name)

            data_path = os.path.join(config.DATA_DIR, f'{args.task_name}/{name}/test.jsonl')
            data = pd.read_json(data_path, lines=True).to_dict('records')

            sent1 = [d['sentence1'] for d in data]
            sent2 = [d['sentence2'] for d in data]

            logits1 = model(sent1, return_logits=True).cpu().numpy()
            logits2 = model(sent2, return_logits=True).cpu().numpy()

            logits = np.stack([logits1, logits2], axis=0)

            logits_dir = os.path.join(config.EXPERIMENT_DIR, f'logits/pretrained/{args.task_name}/{name}')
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

            logits_dir = os.path.join(config.EXPERIMENT_DIR, f'logits/pretrained/{args.task_name}/{name}/test')
            types = ['corpus', 'queries']
            for type in types:
                if not os.path.isfile(os.path.join(logits_dir, f'{type}.npy')):
                    data_path = os.path.join(config.DATA_DIR, f'{args.task_name}/{name}/test/{type}.jsonl')
                    data = pd.read_json(data_path, lines=True).to_dict('records')

                    sentences = [d['text'] for d in data]

                    logits = model(sentences, return_logits=True).cpu().numpy()
                    print(logits.shape)

                    save_np(logits, logits_dir, f'{type}.npy')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(sys.argv[0], conflict_handler='resolve')
    parser.add_argument('--model_name_encoder', type=str, default='WhereIsAI/UAE-Large-V1')
    parser.add_argument('--task_name', type=str, default='sts')
    args = parser.parse_args()
    main(args)

# python -B -m src.calc_logits_pretrained --task_name sts
# python -B -m src.calc_logits_pretrained --task_name clustering
# python -B -m src.calc_logits_pretrained --task_name retrieval
