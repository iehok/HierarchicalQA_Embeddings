# HierarchicalQA_Embeddings

This is the official implementation of the paper **[Interpretable Text Embeddings Based on Hierarchical Questions](https://arxiv.org/abs/2611.06402)**.

## 💡 Method Overview

A QA-based text embedding is a vector of yes/no answers: each dimension corresponds to a question that a reader can inspect. This work organizes the questions into four levels, from broad questions at level 1 to more specific questions at level 4. It combines recursive clustering of MEDI2 texts, contrastive question generation, question filtering, and a classifier trained to predict each answer.

The key addition is **question alignment**. A natural language inference model links a specific question to a broader question in its parent cluster when the specific question entails the broader one. During interpretation, several detailed questions can then be summarized by the same parent question, reducing the number a person needs to read.

The paper uses [`UAE-large-v1`](https://huggingface.co/WhereIsAI/UAE-Large-V1) as the base text encoder, [`gpt-4o-mini`](https://developers.openai.com/api/docs/models/gpt-4o-mini) for question generation and answers, and [`mDeBERTa-base-v3`](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) for entailment-based alignment.

## 🗂️ Directory structure

```text
.
|-- datasets/
|   |-- questions/
|   `-- declarative_sentences/
|-- figures/
|-- src/
|   |-- config.py
|   |-- prepare_data.py
|   |-- encode_medi2.py
|   |-- recursive_clustering.py
|   |-- generate_*.py
|   |-- prepare_train_data.py
|   |-- train_qa_models*.py
|   |-- calc_*.py
|   `-- plot_*.py
|-- templates/
|-- requirements.txt
`-- LICENSE
```

The scripts also write to `experiments/` for embeddings, cluster assignments, checkpoints, logits, and results. That directory is **not included** in this repository. The checked-in `datasets/` contains generated questions and declarative sentences; it does not include the MEDI2 source data, evaluation datasets, or training labels.

## ⚙️ Installation

Run commands from the repository root. This is a collection of Python modules, not an installable Python package. The training and clustering code requires an NVIDIA GPU: it uses CUDA directly and calls Faiss K-means with `gpu=True`. Linux x86-64 is the practical setup for GPU Faiss; its [installation guide](https://github.com/facebookresearch/faiss/blob/main/INSTALL.md) lists the supported packages.

1. Create a Python 3.11 environment:

   ```bash
   conda create -n hierarchicalqa python=3.11
   conda activate hierarchicalqa
   ```
2. Install GPU Faiss and a CUDA-enabled PyTorch build. Follow the [PyTorch installer](https://pytorch.org/get-started/locally/) for the CUDA version supported by your machine. For Faiss, use its documented Conda channels:

   ```bash
   conda install -c pytorch -c nvidia -c conda-forge faiss-gpu
   ```
3. Install the remaining Python dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

   NumPy 2 or newer is required because several scripts use `np.concat`. For `src.plot_concreteness`, also install the NLTK data used by its tokenizer and stopword list:

   ```bash
   python -m nltk.downloader punkt punkt_tab stopwords
   ```
4. Replace the machine-specific paths at the top of [`src/config.py`](src/config.py) with paths on your system. For a checkout that stores inputs and outputs under the repository root, use:

   ```python
   ROOT = Path(__file__).resolve().parents[1]
   DATA_DIR = ROOT / 'datasets'
   EXPERIMENT_DIR = ROOT / 'experiments'
   FIGURE_DIR = ROOT / 'figures'
   TEMPLATE_DIR = ROOT / 'templates'
   ```

   Put these assignments inside `Config`, replacing its existing four directory assignments.
5. To run the question generation or training-data preparation scripts, provide an API key for the chosen decoder model. The default is `gpt-4o-mini`; `src/utils.py` reads `OPENAI_API_KEY` from the environment, and the scripts load a local `.env` file with `python-dotenv`. For example:

   ```text
   OPENAI_API_KEY=your_key_here
   ```

   Put that line in an untracked `.env` file at the repository root, or set the environment variable by another method. These scripts submit batch API requests, which may take time and incur provider charges.

## 🚀 Reproducing the pipeline

The example below uses the paper's `+2` strategy with `with_t=False`, the default in the scripts. Run it from the repository root after setting the paths and installing dependencies. The `with_t=True` files use an additional top-`t` filter.

The current checkout contains merge conflict markers in `prepare_train_data.py`, `train_qa_models.py`, and `plot_sim_and_prob.py`. Resolve them before running steps 3 and 4.

1. Obtain the [MEDI2 dataset](https://huggingface.co/datasets/GritLM/MEDI2) JSONL files and place them in `datasets/MEDI2/`. `prepare_medi2()` expects each record to contain `pos` and `neg` sentence pairs. Build its unique sentence list:

   ```bash
   python -c "from src.prepare_data import prepare_medi2; prepare_medi2()"
   ```
2. Encode the sentences and cluster them. The encoder writes `experiments/embeddings/0.npy`, while downstream scripts read `experiments/embeddings/sentences.npy`; copy the file before clustering:

   ```bash
   python -m src.encode_medi2
   cp experiments/embeddings/0.npy experiments/embeddings/sentences.npy
   python -m src.recursive_clustering
   ```

   `recursive_clustering` creates cluster indices and centroids for layers 1 through 4. Layer 0 artifacts are not generated by that script.
3. Use the included layer 1 questions to generate training labels and train its classifier:

   ```bash
   python -m src.prepare_train_data --cur_layer 1 --strategy +2
   python -m src.train_qa_models --cur_layer 1 --strategy +2
   ```

   Repeat the last two commands with `--cur_layer 2`, `3`, and `4` to train those layers. `prepare_train_data` submits batch API requests. To regenerate the questions themselves, run `python -m src.generate_questions --cur_layer 1 --strategy +2` after clustering, then repeat per layer. This overwrites the corresponding checked-in question file.
4. Align questions across levels using the included declarative-sentence files and the paper's mDeBERTa NLI model:

   ```bash
   python -m src.plot_sim_and_prob --strategy +2
   ```

   This writes question mappings and entailment probabilities to `experiments/`. To regenerate the declarative sentences first, use `python -m src.generate_declarative_sentences --strategy +2`; it makes batch API requests and overwrites the checked-in CSV files.
5. Prepare the STS, clustering, or retrieval datasets with `src.prepare_data`. To prepare STS, run the following command.

   ```bash
   python -c "from src.prepare_data import prepare_sts; prepare_sts()"
   ```

   Run `python -m src.prepare_data` to prepare all datasets, starting with MEDI2.

   Run `src.calc_logits` and `src.calc_scores_and_cl` for the chosen task. Evaluation requires training labels and checkpoints for **layers 0 through 4**. Preparing the layer 0 labels also requires that layer's cluster indices and centroids. Use `src.calc_cl_reduced` to compute cognitive load from the logits and question mappings.

## 📁 Data and output conventions

- `datasets/questions/<strategy>/with_t=<True|False>/<layer>.jsonl` contains the selected question records. `+2` and `*2` are strategy names defined in `src/config.py`.
- `datasets/declarative_sentences/<strategy>/with_t=<True|False>/<layer>.csv` contains generated declarative forms.
- `datasets/train/...` and `experiments/models/...` are produced during label generation and training; neither is checked in.
- Defaults for models, batch sizes, and generation parameters are in each script's `--help` output and in `src/config.py`. Run `python -m src.<module> --help` from the repository root to inspect a module's options.

## 📚 Citation

```bibtex
@misc{oda2026interpretabletextembeddingsbased,
      title={Interpretable Text Embeddings Based on Hierarchical Questions}, 
      author={Kohei Oda and Po-Min Chuang and Kiyoaki Shirai and Natthawut Kertkeidkachorn},
      year={2026},
      eprint={2611.06402},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2611.06402}, 
}
```

## 📄 License

This repository is released under the [MIT License](LICENSE).
