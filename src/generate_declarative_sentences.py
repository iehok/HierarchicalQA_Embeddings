import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from src.config import Config
from src.utils import batch_processing, format_convert_prompt, get_req

config = Config()
load_dotenv()


def main(args):
    for l in range(1, 5):
        questions_dir = os.path.join(config.DATA_DIR, f'questions/{args.strategy}/with_t={args.with_t}')
        question_info = pd.read_json(os.path.join(questions_dir, f'{l}.jsonl'), lines=True).to_dict('records')
        questions = [d['question'] for d in question_info]

        batches_dir = os.path.join(config.DATA_DIR, f'batches_convert/{args.strategy}/with_t={args.with_t}')
        Path(batches_dir).mkdir(parents=True, exist_ok=True)
        batch = []
        for i, question in enumerate(questions):
            prompt = format_convert_prompt(question)
            req = get_req(f'{i}', args.model_name_decoder, prompt)
            batch.append(req)
        pd.DataFrame(batch).to_json(os.path.join(batches_dir, f'{l}.jsonl'), force_ascii=False, lines=True, orient='records')

        outputs_dir = os.path.join(config.DATA_DIR, f'outputs_convert/{args.strategy}/with_t={args.with_t}')
        Path(outputs_dir).mkdir(parents=True, exist_ok=True)
        content_path = os.path.join(outputs_dir, f'{l}.jsonl')
        if not os.path.isfile(content_path):
            batch_processing(args, os.path.join(batches_dir, f'{l}.jsonl'), content_path)

        content = pd.read_json(content_path, lines=True).to_dict('records')
        declarative_sentences = [c['response']['body']['choices'][0]['message']['content'] for c in content]
        declarative_sentences_dir = os.path.join(config.DATA_DIR, f'declarative_sentences/{args.strategy}/with_t={args.with_t}')
        Path(declarative_sentences_dir).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(declarative_sentences).to_csv(os.path.join(declarative_sentences_dir, f'{l}.csv'), index=False, header=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(sys.argv[0], conflict_handler='resolve')
    parser.add_argument('--model_name_decoder', type=str, default='gpt-4o-mini')
    parser.add_argument('--strategy', type=str, default='+2')
    parser.add_argument('--with_t', action='store_true')
    args = parser.parse_args()
    main(args)

# python -B -m src.generate_declarative_sentences
# python -B -m src.generate_declarative_sentences --strategy *2
# python -B -m src.generate_declarative_sentences --with_t
