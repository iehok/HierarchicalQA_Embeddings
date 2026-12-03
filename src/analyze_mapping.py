import argparse
import os
import sys

import pandas as pd

from src.config import Config
from src.utils import load_np

config = Config()


def main(args):
    layer_to_questions = {}
    for l in range(1, 5):
        questions_dir = os.path.join(config.DATA_DIR, f'questions/{args.strategy}/with_t={args.with_t}')
        questions = pd.read_json(os.path.join(questions_dir, f'{l}.jsonl'), lines=True).to_dict('records')
        layer_to_questions[l] = questions

    mapped_indices_dir = os.path.join(config.EXPERIMENT_DIR, f'mapped_indices/{args.strategy}/with_t={args.with_t}/{args.mapping_type}')
    for diff in range(1, 4):
        for l in range(1, 5 - diff):
            l_start = l
            l_goal = l + diff
            print('--*--*--*--*--*--*--*--')
            print(f'{l_goal}→{l_start}')
            mapped_indices = load_np(os.path.join(mapped_indices_dir, f'{l_goal}→{l_start}.npy'))
            indices_sampled = list(range(5))
            mapped_indices_sampled = mapped_indices[indices_sampled]
            for idx1, idx2 in zip(indices_sampled, mapped_indices_sampled):
                print(f'{layer_to_questions[l_goal][idx1]['question']}→{layer_to_questions[l_start][idx2]['question']}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(sys.argv[0], conflict_handler='resolve')
    parser.add_argument('--mapping_type', type=str, default='prob')
    parser.add_argument('--model_name_encoder', type=str, default='WhereIsAI/UAE-Large-V1')
    parser.add_argument('--model_name_nli', type=str, default='MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7')
    parser.add_argument('--strategy', type=str, default='+2')
    parser.add_argument('--with_t', action='store_true')
    args = parser.parse_args()
    main(args)

# python -B -m src.analyze_mapping
