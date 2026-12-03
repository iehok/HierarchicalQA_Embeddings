from pathlib import Path


class Config:
    PROJECT_NAME = 'HierarchicalQA_Embeddings'
    DATA_DIR = 'YOUR_DATA_DIR'
    EXPERIMENT_DIR = 'YOUR_EXPERIMENT_DIR'
    FIGURE_DIR = 'YOUR_FIGURE_DIR'
    TEMPLATE_DIR = 'YOUR_TEMPLATE_DIR'

    model_name_to_api_key = {
        'deepseek-v4-flash': 'DEEPSEEK_API_KEY',
        'deepseek-v4-pro': 'DEEPSEEK_API_KEY',
        'gpt-5.4': 'OPENAI_API_KEY',
        'gpt-4o-mini': 'OPENAI_API_KEY',
    }

    model_name_to_base_url = {
        'deepseek-v4-flash': 'https://api.deepseek.com',
        'deepseek-v4-pro': 'https://api.deepseek.com',
        'gpt-5.4': 'https://api.openai.com/v1',
        'gpt-4o-mini': 'https://api.openai.com/v1',
    }

    strategy_to_layer_to_params = {
        '+2': {
            0: {
                'n_clusters_hard': 3,
                'n_samples_pos': 6,
                'n_samples_hard': 18,
                'n_samples_easy': 18,
                'n_probes_pos': 5,
                'n_probes_hard': 3,
                'n_probes_easy': 2,
                'theta': 0.8,
                't': 4,
            },
            1: {
                'n_clusters_hard': 3,
                'n_samples_pos': 12,
                'n_samples_hard': 36,
                'n_samples_easy': 36,
                'n_probes_pos': 5,
                'n_probes_hard': 3,
                'n_probes_easy': 2,
                'theta': 0.8,
                't': 4,
            },
            2: {
                'n_clusters_hard': 3,
                'n_samples_pos': 10,
                'n_samples_hard': 30,
                'n_samples_easy': 30,
                'n_probes_pos': 5,
                'n_probes_hard': 3,
                'n_probes_easy': 2,
                'theta': 0.8,
                't': 4,
            },
            3: {
                'n_clusters_hard': 3,
                'n_samples_pos': 8,
                'n_samples_hard': 24,
                'n_samples_easy': 24,
                'n_probes_pos': 5,
                'n_probes_hard': 3,
                'n_probes_easy': 2,
                'theta': 0.8,
                't': 4,
            },
            4: {
                'n_clusters_hard': 3,
                'n_samples_pos': 6,
                'n_samples_hard': 18,
                'n_samples_easy': 18,
                'n_probes_pos': 5,
                'n_probes_hard': 3,
                'n_probes_easy': 2,
                'theta': 0.8,
                't': 4,
            },
        },
        '*2': {
            0: {
                'n_clusters_hard': 3,
                'n_samples_pos': 6,
                'n_samples_hard': 18,
                'n_samples_easy': 18,
                'n_probes_pos': 5,
                'n_probes_hard': 3,
                'n_probes_easy': 2,
                'theta': 0.8,
                't': 4,
            },
            1: {
                'n_clusters_hard': 3,
                'n_samples_pos': 48,
                'n_samples_hard': 144,
                'n_samples_easy': 144,
                'n_probes_pos': 5,
                'n_probes_hard': 3,
                'n_probes_easy': 2,
                'theta': 0.8,
                't': 4,
            },
            2: {
                'n_clusters_hard': 3,
                'n_samples_pos': 24,
                'n_samples_hard': 72,
                'n_samples_easy': 72,
                'n_probes_pos': 5,
                'n_probes_hard': 3,
                'n_probes_easy': 2,
                'theta': 0.8,
                't': 4,
            },
            3: {
                'n_clusters_hard': 3,
                'n_samples_pos': 12,
                'n_samples_hard': 36,
                'n_samples_easy': 36,
                'n_probes_pos': 5,
                'n_probes_hard': 3,
                'n_probes_easy': 2,
                'theta': 0.8,
                't': 4,
            },
            4: {
                'n_clusters_hard': 3,
                'n_samples_pos': 6,
                'n_samples_hard': 18,
                'n_samples_easy': 18,
                'n_probes_pos': 5,
                'n_probes_hard': 3,
                'n_probes_easy': 2,
                'theta': 0.8,
                't': 4,
            },
        },
    }
