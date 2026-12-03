import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from src.config import Config
from src.models import MultiTaskClassifier
from src.utils import load_np

config = Config()


class Data(Dataset):
    def __init__(self, ids, targets, embeddings):
        self.ids = ids
        self.targets = targets
        self.embeddings = embeddings

    def __len__(self):
        return np.max([len(target) for target in self.targets])

    def __getitem__(self, idx):
        return {
            'ids': self.ids,
            'indices': [idx if len(target) > idx else -1 for target in self.targets],
        }

    def collate_fn(self, batch):
        return {
            'ids': self.ids,
            'targets': [torch.tensor([float(self.targets[i][d['indices'][i]]) for d in batch if d['indices'][i] != -1]).unsqueeze(1) for i in range(len(self.ids))],
            'embeddings': [torch.cat([self.embeddings[i][d['indices'][i]].unsqueeze(0) for d in batch if d['indices'][i] != -1], dim=0) for i in range(len(self.ids))],
        }


class PLModule(pl.LightningModule):
    def __init__(self, n_labels, hidden_size, lr=1e-3):
        super().__init__()
        self.model = MultiTaskClassifier(n_labels, hidden_size)
        self.lr = lr

    def forward(self, batch):
        return self.model(batch)

    def training_step(self, batch, batch_idx):
        loss = self(batch)
        return loss

    def on_validation_start(self):
        self.preds = []
        self.golds = []

    def validation_step(self, batch, batch_idx):
        ids = batch['ids']
        targets = batch['targets']
        embeddings = batch['embeddings']
        for id, target, emb in zip(ids, targets, embeddings):
            with torch.no_grad():
                logits = self.model.classifiers[id](emb)
                probs = F.sigmoid(logits)
                thr = 0.5
                ans = torch.where(probs > thr, 1.0, 0.0)
            pred = ans
            gold = target
            self.preds.append(pred)
            self.golds.append(gold)

    def on_validation_end(self):
        preds = torch.cat(self.preds, dim=0)
        golds = torch.cat(self.golds, dim=0)
        is_correct = torch.where(preds == golds, 1.0, 0.0)
        acc = (is_correct.sum() / is_correct.numel()).item()
        print('acc:', acc)

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self.lr
        )


def main(args):
    embeddings_dir = os.path.join(config.EXPERIMENT_DIR, 'embeddings')
    embeddings_all = load_np(os.path.join(embeddings_dir, 'sentences.npy'))
    embeddings_all = torch.from_numpy(embeddings_all)

    train_dir = os.path.join(config.DATA_DIR, f'train/{args.strategy}/with_t={args.with_t}')
    data = pd.read_json(os.path.join(train_dir, f'{args.cur_layer}.jsonl'), lines=True).to_dict('records')

    hidden_size = embeddings_all.size(1)

    pl_module = PLModule(n_labels=len(data), hidden_size=hidden_size)

    model_dir = os.path.join(config.EXPERIMENT_DIR, f'models/{args.strategy}/with_t={args.with_t}/{args.cur_layer}')
    Path(model_dir).mkdir(parents=True, exist_ok=True)

    chunk_size = len(data)
    n_chunks = (len(data) - 1) // chunk_size + 1
    for i in range(n_chunks):
        print(f'{min((i + 1) * chunk_size, len(data))}/{len(data)}')
        chunk = data[i * chunk_size:min((i + 1) * chunk_size, len(data))]

        ids = list(range(i * chunk_size, min((i + 1) * chunk_size, len(data))))
        targets = [d['answers'] for d in chunk]  # (chunk_size, n_train_data)
        indices = [d['sent_indices'] for d in chunk]  # (chunk_size, n_train_data)
        embeddings = [embeddings_all[idx] for idx in indices]  # (chunk_size, n_train_data, hidden_size)

        print('max n_train_data:', np.max([len(x) for x in targets]))
        print('min n_train_data:', np.min([len(x) for x in targets]))

        # train_data = Data(ids, targets, embeddings)
        # train_loader = DataLoader(train_data, collate_fn=train_data.collate_fn, batch_size=20, shuffle=True, num_workers=8, pin_memory=True)
        # trainer = pl.Trainer(accelerator='gpu', devices=1, max_epochs=10, logger=False, enable_checkpointing=False, precision='16-mixed')
        # trainer.fit(pl_module, train_loader)

        targets_train = []
        targets_val = []
        embeddings_train = []
        embeddings_val = []
        for idx, target in zip(indices, targets):
            idx_train, idx_val, target_train, target_val = train_test_split(idx, target, test_size=0.2, random_state=1)
            emb_train = embeddings_all[idx_train]
            emb_val = embeddings_all[idx_val]
            targets_train.append(target_train)
            targets_val.append(target_val)
            embeddings_train.append(emb_train)
            embeddings_val.append(emb_val)
        train_data = Data(ids, targets_train, embeddings_train)
        val_data = Data(ids, targets_val, embeddings_val)
        train_loader = DataLoader(train_data, collate_fn=train_data.collate_fn, batch_size=20, shuffle=True, num_workers=8, pin_memory=True)
        val_loader = DataLoader(val_data, collate_fn=val_data.collate_fn, batch_size=20, shuffle=False, num_workers=8, pin_memory=True)
        trainer = pl.Trainer(accelerator='gpu', devices=1, max_epochs=10, logger=False, enable_checkpointing=False)
        trainer.fit(pl_module, train_loader, val_loader)

        # if (i + 1) % args.check_per == 0:
        #     torch.save(pl_module.model.state_dict(), os.path.join(model_dir, f'checkpoint_{i + 1}.pt'))

    # torch.save(pl_module.model.state_dict(), os.path.join(model_dir, 'checkpoint.pt'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(sys.argv[0], conflict_handler='resolve')
    parser.add_argument('--check_per', type=int, default=1000)
    parser.add_argument('--cur_layer', type=int, default=0)
    parser.add_argument('--model_name_decoder', type=str, default='gpt-4o-mini')
    parser.add_argument('--model_name_encoder', type=str, default='WhereIsAI/UAE-Large-V1')
    parser.add_argument('--strategy', type=str, default='+2')
    parser.add_argument('--with_t', action='store_true')
    args = parser.parse_args()
    main(args)

# python -B -m src.train_qa_models_k_fold
# python -B -m src.train_qa_models_k_fold --cur_layer 1
# python -B -m src.train_qa_models_k_fold --cur_layer 2
# python -B -m src.train_qa_models_k_fold --cur_layer 3
# python -B -m src.train_qa_models_k_fold --cur_layer 4

# python -B -m src.train_qa_models_k_fold --strategy *2
# python -B -m src.train_qa_models_k_fold --cur_layer 1 --strategy *2
# python -B -m src.train_qa_models_k_fold --cur_layer 2 --strategy *2
# python -B -m src.train_qa_models_k_fold --cur_layer 3 --strategy *2
# python -B -m src.train_qa_models_k_fold --cur_layer 4 --strategy *2

# python -B -m src.train_qa_models_k_fold --with_t
# python -B -m src.train_qa_models_k_fold --cur_layer 1 --with_t
# python -B -m src.train_qa_models_k_fold --cur_layer 2 --with_t
# python -B -m src.train_qa_models_k_fold --cur_layer 3 --with_t
# python -B -m src.train_qa_models_k_fold --cur_layer 4 --with_t
