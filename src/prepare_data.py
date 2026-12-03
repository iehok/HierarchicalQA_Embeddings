import os
import random
import sys
from pathlib import Path

import mteb
import pandas as pd
from beir import util
from beir.datasets.data_loader import GenericDataLoader
from tqdm import tqdm

from datasets import load_dataset
from src.config import Config
from src.utils import save_json

config = Config()


def prepare_medi2():
    # https://github.com/dukesun99/CQG-MBQA/tree/main#medi2-dataset
    data_dir = os.path.join(config.DATA_DIR, 'MEDI2')
    file_names = os.listdir(data_dir)
    file_names = [file_name for file_name in file_names if file_name.endswith('.jsonl') and not file_name.startswith('task')]
    sentences = []
    for file_name in file_names:
        data = pd.read_json(os.path.join(data_dir, file_name), lines=True).to_dict('records')
        for d in tqdm(data):
            sentences.append(d['pos'][0][1])
            sentences.append(d['neg'][0][1])
    sentences = sorted(list(set(sentences)))
    output_dir = os.path.join(config.DATA_DIR, 'sentences')
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sentences).to_csv(os.path.join(output_dir, 'medi2.csv'), index=False, header=False)


def prepare_sts():
    data_names = [
        ('mteb/sts12-sts', 'sts12'),
        ('mteb/sts13-sts', 'sts13'),
        ('mteb/sts14-sts', 'sts14'),
        ('mteb/sts15-sts', 'sts15'),
        ('mteb/sts16-sts', 'sts16'),
        ('mteb/stsbenchmark-sts', 'stsb'),
        ('mteb/sickr-sts', 'sickr')
    ]
    splits = ['train', 'validation', 'test']
    for name in data_names:
        data = load_dataset(name[0])
        for split in splits:
            if split in data:
                data_split = data[split]
                data_split = [{'sentence1': d['sentence1'], 'sentence2': d['sentence2'], 'score': d['score']} for d in data_split]
                output_dir = os.path.join(config.DATA_DIR, f'sts/{name[1]}')
                Path(output_dir).mkdir(parents=True, exist_ok=True)
                pd.DataFrame(data_split).to_json(os.path.join(output_dir, f'{split}.jsonl'), force_ascii=False, lines=True, orient='records')


def prepare_sentences_sts():
    data_names = ['sts12', 'sts13', 'sts14', 'sts15', 'sts16', 'stsb', 'sickr']
    sentences = []
    for name in data_names:
        data_path = os.path.join(config.DATA_DIR, f'sts/{name}/train.jsonl')
        if os.path.isfile(data_path):
            data = pd.read_json(data_path, lines=True).to_dict('records')
            for d in data:
                sentences.append(d['sentence1'])
                sentences.append(d['sentence2'])
    sentences = sorted(list(set(sentences)))
    output_dir = os.path.join(config.DATA_DIR, 'sentences')
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sentences).to_csv(os.path.join(output_dir, 'sts.csv'), index=False, header=False)


def prepare_clustering():
    data_names = [
        ('TwentyNewsgroupsClustering', 'tng'),
        ('StackExchangeClusteringP2P', 'sep2p'),
        ('BiorxivClusteringP2P', 'brp2p'),
        ('BiorxivClusteringS2S', 'brs2s'),
        ('MedrxivClusteringP2P', 'mrp2p'),
        ('MedrxivClusteringS2S', 'mrs2s'),
        ('RedditClusteringP2P', 'rdp2p')
    ]
    for name in data_names:
        task = mteb.get_task(name[0])
        task.load_data()
        data = task.dataset['test']
        output_dir = os.path.join(config.DATA_DIR, f'clustering/{name[1]}')
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(data).to_json(os.path.join(output_dir, 'test.jsonl'), force_ascii=False, lines=True, orient='records')


def prepare_retrieval():
    data_names = [
        # ('MSMARCO', 'msmarco'),
        ('ArguAna', 'arguana'),
        ('FiQA2018', 'fqa'),
        ('NFCorpus', 'nfc'),
        ('SCIDOCS', 'scidocs'),
        ('SciFact', 'scifact')
    ]
    for name in data_names:
        print(name[1])
        task = mteb.get_task(name[0])
        task.load_data()
        data = task.dataset['default']['test']
        output_dir = os.path.join(config.DATA_DIR, f'retrieval/{name[1]}/test')
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(data['corpus']).to_json(os.path.join(output_dir, 'corpus.jsonl'), force_ascii=False, lines=True, orient='records')
        pd.DataFrame(data['queries']).to_json(os.path.join(output_dir, 'queries.jsonl'), force_ascii=False, lines=True, orient='records')
        save_json(data['relevant_docs'], output_dir, 'relevant_docs.json')
        print(len(data['corpus']), len(data['queries']))


def prepare_msmarco():
    # https://github.com/dukesun99/CQG-MBQA/blob/main/framework/msmarco.py
    output_dir = os.path.join(config.DATA_DIR, 'retrieval/msmarco/test')
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if not os.path.isdir(os.path.join(output_dir, 'msmarco')):
        url = 'https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/msmarco.zip'
        util.download_and_unzip(url, output_dir)

    corpus, queries, qrels = GenericDataLoader(data_folder=os.path.join(output_dir, 'msmarco')).load(split='dev')

    gold_docs = {d_id for q_id in qrels for d_id in qrels[q_id]}
    print(type(gold_docs), len(gold_docs))

    random.seed(42)

    selected_corpus = gold_docs
    target_size = int(len(corpus) * 0.01)
    additional_docs_needed = max(0, target_size - len(selected_corpus))
    remaining_docs = list(set(corpus.keys()) - selected_corpus)
    additional_docs = random.sample(remaining_docs, min(additional_docs_needed, len(remaining_docs)))
    selected_corpus.update(additional_docs)

    corpus = {d_id: corpus[d_id] for d_id in selected_corpus}
    corpus = [{'id': k, 'title': v['title'], 'text': v['text']} for k, v in corpus.items()]
    pd.DataFrame(corpus).to_json(os.path.join(output_dir, 'corpus.jsonl'), force_ascii=False, lines=True, orient='records')

    queries = [{'id': k, 'text': v} for k, v in queries.items()]
    pd.DataFrame(queries).to_json(os.path.join(output_dir, 'queries.jsonl'), force_ascii=False, lines=True, orient='records')

    save_json(qrels, output_dir, 'relevant_docs.json')

    print(len(corpus), len(queries), len(qrels))


if __name__ == '__main__':
    prepare_medi2()
    prepare_sts()
    prepare_sentences_sts()
    prepare_clustering()
    prepare_retrieval()
    prepare_msmarco()

# python -B -m src.prepare_data
