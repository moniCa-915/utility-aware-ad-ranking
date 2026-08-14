# Utility-Aware Ad Ranking with Multi-Task Learning

Ranks ads by their **expected business value** rather than click-through rate alone, using multi-task deep learning on the [Criteo Attribution Dataset](https://huggingface.co/datasets/criteo/criteo-attribution-dataset).

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue)](#)
[![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-orange)](#)
<!-- Update the next badge with the actual GitHub owner/repo after the public repository is created. -->
[![CI](https://img.shields.io/github/actions/workflow/status/moniCa-915/utility-aware-ad-ranking/ci.yml?branch=main&label=CI)](https://github.com/moniCa-915/utility-aware-ad-ranking/actions)

## Why utility-aware ranking?

Click-through rate (CTR) tells you how often an ad is clicked, but not how much value it creates. An ad can generate a click yet lead to no conversion, while a lower-CTR ad may drive the sales that actually matter. This project ranks ads by predicted **attributed conversion value**, so ranking decisions optimize for outcomes the business cares about.

The approach has three parts:

1. **Multi-task prediction** — a shared representation predicts both `p(click)` and `p(attribution)` for each ad impression.
2. **Utility-aware ranking** — ads are ranked by expected utility (attribution probability times logged cost) instead of CTR.
3. **Temporally safe evaluation** — models are split, trained, and tested strictly in chronological order with leakage columns removed, so metrics reflect how the model would behave on future traffic.

## Architecture

![Model architecture](figures/architecture.png)

A single multi-task model consumes **hashed categorical features** (campaign + 9 categorical fields) and **dense features** (logged cost and time-since-last-click), and emits two logits per impression: click probability and attribution probability. Optionally, a per-user GRU encodes the user's last K impressions to capture recency and cross-campaign context.

## Models

| Model | Description |
| --- | --- |
| `prior` | Global empirical prior baseline (no learning). |
| `campaign_prior` | Per-campaign empirical prior baseline. |
| `LinearMTL` | Logistic-regression style multi-task baseline over hashed fields. |
| `EmbeddingMLP` | Learned embeddings + MLP trunk, multi-task head. |
| `DeepFM` | Factorization machine first-/second-order interactions + deep trunk. |
| `GRUMTL` | Embeddings + MLP trunk conditioned on a GRU encoding of the user's last K impressions (K = 10 or 30), with multi-task or attribution-only heads. |

## Evaluation methodology

To avoid optimistic leakage, the pipeline:

- **Drops leakage columns** (`conversion*`, `attribution`, `click*`, `cpo`) from the feature set at train time.
- **Splits chronologically** (70 / 15 / 15 by timestamp) — no random shuffling, so validation and test sets are strictly in the future of training.
- **Reports both prediction and ranking metrics** on validation and test:
  - Prediction: PR-AUC and ROC-AUC for the click and attribution tasks.
  - Ranking: lift vs. a random/prior ranking at Top-1% / 5% / 10% of impressions, plus a utility measure that folds in cost per order.
- **Resumes safely** — completed model rows are detected on restart, so a long run can be continued without retraining.

## Getting started

### 1. Environment

```bash
conda env create -f environment.yml        # creates env `criteo-ads`
conda activate criteo-ads
```

or, with pip:

```bash
pip install -r requirements.txt            # runtime deps
pip install -e ".[dev]"                    # + pytest, ruff
```

`configs/default.yaml` sets `device: auto`, which selects CUDA → Apple MPS → CPU automatically.

### 2. Download the dataset (~6.5 GB)

```bash
python scripts/download_data.py
```

Downloads the Criteo Attribution dataset into `data/` (git-ignored).

### 3. Quick smoke test

Runs the full pipeline (download-free) on synthetic data so you can verify the environment:

```bash
pytest -v
```

### 4. Full experiment run

```bash
python scripts/run_experiments.py
```

Trains every model and writes results to `outputs/runs/<label>_<timestamp>/`:

```
outputs/runs/<run_id>/
├── config.json               # resolved config snapshot
├── data_summary.json         # validation stats
├── feature_metadata.json     # leaked/excluded columns, feature shapes
├── tables/                   # metrics.csv, ranking_metrics.csv, training_records.json
└── figures/                  # model comparison, top-K lift, utility, architecture
```

All of `outputs/` is git-ignored — results are local artifacts.

Useful flags:

```bash
# cap rows for a faster run
python scripts/run_experiments.py --max-rows 2000000

# train a subset of models
python scripts/run_experiments.py --models prior,linear_mtl,gru_k10_mtl

# shorten training
python scripts/run_experiments.py --epochs 1
```

### 5. Diagnostics

```bash
python scripts/build_diagnostics.py --run-dir outputs/runs/<run_id>
```

Summarizes the chosen run and prints the headline metrics per model.

## Repository layout

```
configs/default.yaml         # all experiment configuration
scripts/download_data.py     # dataset downloader
scripts/run_experiments.py   # end-to-end training + evaluation pipeline
scripts/build_diagnostics.py # run-summary reporter
src/criteo_project/
├── constants.py             # column schema and leakage definitions
├── data.py                  # loading, leakage-safe splits, feature prep, history arrays
├── models.py                # LinearMTL, EmbeddingMLP, DeepFM, GRUMTL
├── train_eval.py            # device selection, training, prediction, metrics
└── plots.py                 # architecture / comparison / lift / utility figures
tests/
├── test_data_pipeline.py    # loading, splits, leakage exclusion, history arrays
└── test_smoke_pipeline.py   # end-to-end run on synthetic data
```

## Tests and CI

- `pytest -v` — unit tests plus a full-pipeline smoke test on synthetic data (no downloads needed).
- `ruff check src scripts tests` — lint.
- GitHub Actions (`.github/workflows/ci.yml`) runs lint + tests on every push/PR.

## Related work

- Criteo Attribution Dataset — [Hugging Face](https://huggingface.co/datasets/criteo/criteo-attribution-dataset)
- DeepFM — [Guo et al. (2017)](https://arxiv.org/abs/1703.04247)
- GRU history encoding follows the approach used in streaming/sequential ad-ranking models.
