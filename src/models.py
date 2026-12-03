import torch
import torch.nn.functional as F
from torch import nn


class MultiTaskClassifier(nn.Module):
    # https://github.com/dukesun99/CQG-MBQA/blob/main/framework/mbqa_model.py
    def __init__(self, n_labels, hidden_size):
        super(MultiTaskClassifier, self).__init__()
        self.classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, 8),
                nn.ReLU(),
                nn.Linear(8, 1)
            ) for _ in range(n_labels)
        ]).to('cuda')

    def forward(self, batch):
        ids = batch['ids']
        targets = batch['targets']
        embeddings = batch['embeddings']
        loss = 0
        for id, target, embedding in zip(ids, targets, embeddings):
            logits = self.classifiers[id](embedding)
            loss = loss + F.binary_cross_entropy_with_logits(logits, target)
        loss = loss / len(ids)
        return loss

    def forward_eval(self, embeddings, thr=0.5, return_logits=False):
        with torch.no_grad():
            logits = [classifier(embeddings) for classifier in self.classifiers]
            logits = torch.cat(logits, dim=1)
            probs = F.sigmoid(logits)
            qa_embs = torch.where(probs > thr, 1.0, 0.0)
            return logits if return_logits else qa_embs
