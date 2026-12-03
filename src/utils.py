import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from openai import OpenAI

from src.config import Config

config = Config


def read_txt(path):
    with open(path, 'r') as f:
        lines = f.read().splitlines()
    return lines


def write_txt(lines, dir, file_name):
    Path(dir).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(dir, file_name), 'w') as f:
        f.writelines('\n'.join(lines))


def load_np(path):
    with open(path, 'rb') as f:
        np_array = np.load(f)
    return np_array


def save_np(np_array, dir, file_name):
    Path(dir).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(dir, file_name), 'wb') as f:
        np.save(f, np_array)


def load_json(path):
    with open(path) as f:
        d = json.load(f)
    return d


def save_json(d, dir, file_name):
    Path(dir).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(dir, file_name), 'w') as f:
        json.dump(d, f)


def format_cqg_prompt(samples_pos, samples_neg):
    template = read_txt(os.path.join(config.TEMPLATE_DIR, 'generate_questions.txt'))
    template = [template[:3], template[3:5], template[5:]]
    prompt = template[0] \
        + [f'{i + 1}. {sample}' for i, sample in enumerate(samples_pos)] \
        + template[1] \
        + [f'{i + 1}. {sample}' for i, sample in enumerate(samples_neg)] \
        + template[2]
    prompt = '\n'.join(prompt)
    return prompt


def format_qa_prompt(sentence, questions):
    template = read_txt(os.path.join(config.TEMPLATE_DIR, 'generate_answers.txt'))
    template = [template[:3], template[3:5], template[5:]]
    prompt = template[0] \
        + [sentence] \
        + template[1] \
        + [f'{i + 1}. {question}' for i, question in enumerate(questions)] \
        + template[2]
    prompt = '\n'.join(prompt)
    return prompt


def format_convert_prompt(question):
    template = read_txt(os.path.join(config.TEMPLATE_DIR, 'generate_declarative_sentences.txt'))
    template = [template[:3], template[3:]]
    prompt = template[0] \
        + [question] \
        + template[1]
    prompt = '\n'.join(prompt)
    return prompt


def parse_response_cqg(res):
    lines = res.split('\n')
    lines = ['.'.join(l.split('.')[1:]).strip() for l in lines if re.search(r'\b(?:[1-9][0-9]?)\.', l)]
    return lines


def parse_response_post(res):
    lines = res.split('\n')
    lines = ['.'.join(l.split('.')[1:]).strip() for l in lines if re.search(r'\b(?:[1-9][0-9]?)\.', l)]
    return lines


def batch_processing(args, inputs_path, outputs_path):
    client = OpenAI(api_key=os.getenv(config.model_name_to_api_key[args.model_name_decoder]), base_url=config.model_name_to_base_url[args.model_name_decoder])
    file = client.files.create(file=open(inputs_path, 'rb'), purpose='batch')
    batch = client.batches.create(input_file_id=file.id, endpoint='/v1/chat/completions', completion_window='24h')
    while True:
        batch = client.batches.retrieve(batch.id)
        if batch.status in ['completed']:
            break
        elif batch.status in ['cancelled', 'expired', 'failed']:
            exit()
        time.sleep(10)
    output_file_id = batch.output_file_id
    content = client.files.content(output_file_id)
    with open(outputs_path, 'wb') as f:
        f.write(content.read())


def get_req(custom_id, model_name, prompt):
    return {
        'custom_id': custom_id,
        'method': 'POST',
        'url': '/v1/chat/completions',
        'body': {
            'model': model_name,
            'messages': [{'role': 'system', 'content': prompt}]
        }
    }


def ndcg_at_k(retrieved, relevant_docs, k=10):
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved, start=1):
        relevance = relevant_docs.get(doc_id, 0.0)
        # dcg += ((2**relevance) - 1) / math.log2(rank + 1)
        dcg += relevance / math.log2(rank + 1)

    ideal_relevances = sorted(relevant_docs.values(), reverse=True)[:k]

    idcg = 0.0
    for rank, relevance in enumerate(ideal_relevances, start=1):
        idcg += relevance / math.log2(rank + 1)

    if idcg == 0:
        return 0.0

    return dcg / idcg
