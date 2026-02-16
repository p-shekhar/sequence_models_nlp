# Sequence Models for Language Modeling

This repository implements classic neural language models with a shared training and evaluation workflow.

- Baseline: Bengio-style Neural Probabilistic Language Model (NPLM)
- Comparison models: Simple RNN and LSTM language models
- Shared support for:
  - PTB and custom text-file datasets
  - checkpointing and metrics
  - next-token prediction and text generation
  - embedding analysis (neighbors, similarity, analogy, plots)

## Models

- `src/models/nplm.py`: feed-forward N-gram language model with optional direct connection.
- `src/models/rnn.py`: simple stacked `nn.RNN` language model over fixed context windows.
- `src/models/lstm.py`: stacked `nn.LSTM` language model over fixed context windows.

## Project Structure

- `main.py`: top-level CLI entrypoint.
- `src/train/train_nplm.py`: NPLM training loop.
- `src/train/train_rnn.py`: RNN training loop (with per-batch progress bars).
- `src/train/train_lstm.py`: LSTM training loop (with per-batch progress bars).
- `scripts/use_nplm.py`: inference + embedding tooling for NPLM.
- `scripts/use_rnn.py`: inference + embedding tooling for RNN.
- `scripts/use_lstm.py`: inference + embedding tooling for LSTM.
- `configs/config_nplm.yaml`: default NPLM config.
- `configs/config_rnn.yaml`: default RNN config.
- `configs/config_lstm.yaml`: default LSTM config.
- `scripts/download_PTB.py`: PTB downloader.
- `scripts/download_wikitext2.py`: WikiText-2 downloader.
- `scripts/download_wikitext103.py`: WikiText-103 downloader.

## Environment

This project uses `uv` + Python 3.13 (see `pyproject.toml`).

```bash
uv sync
```

## CLI Overview

```bash
uv run python main.py -h
```

Available commands:

- `train-nplm`
- `use-nplm`
- `train-rnn`
- `use-rnn`
- `train-lstm`
- `use-lstm`

## Datasets

Supported training dataset modes:

- `ptb`: expects PTB filenames in a directory.
- `text-files`: requires explicit `--train-file --valid-file --test-file`.

### Download PTB

```bash
uv run python scripts/download_PTB.py
```

### Download WikiText-2

```bash
uv run python scripts/download_wikitext2.py
```

### Download WikiText-103

```bash
uv run python scripts/download_wikitext103.py
```

## Quickstart: NPLM Baseline

Train with default config:

```bash
uv run python main.py train-nplm --config configs/config_nplm.yaml
```

Train on WikiText-103:

```bash
uv run python main.py train-nplm \
  --dataset text-files \
  --train-file data/wikitext-103/wiki.train.tokens \
  --valid-file data/wikitext-103/wiki.valid.tokens \
  --test-file data/wikitext-103/wiki.test.tokens
```

Use a trained checkpoint:

```bash
uv run python main.py use-nplm --prompt "the meaning of life is" --top-k 10 --generate 25
```

## Quickstart: RNN

Train with default config:

```bash
uv run python main.py train-rnn --config configs/config_rnn.yaml
```

Train on WikiText-103:

```bash
uv run python main.py train-rnn \
  --dataset text-files \
  --train-file data/wikitext-103/wiki.train.tokens \
  --valid-file data/wikitext-103/wiki.valid.tokens \
  --test-file data/wikitext-103/wiki.test.tokens
```

Use a trained checkpoint:

```bash
uv run python main.py use-rnn --prompt "the meaning of life is" --top-k 10 --generate 25
```

## Quickstart: LSTM

Train with default config:

```bash
uv run python main.py train-lstm --config configs/config_lstm.yaml
```

Train on WikiText-103:

```bash
uv run python main.py train-lstm \
  --dataset text-files \
  --train-file data/wikitext-103/wiki.train.tokens \
  --valid-file data/wikitext-103/wiki.valid.tokens \
  --test-file data/wikitext-103/wiki.test.tokens
```

Use a trained checkpoint:

```bash
uv run python main.py use-lstm --prompt "the meaning of life is" --top-k 10 --generate 25
```

## Embedding Analysis

`use-nplm`, `use-rnn`, and `use-lstm` support:

- token vector inspection: `--token`
- nearest neighbors: `--similar`
- pair cosine: `--pair-sim`
- analogies: `--analogy`
- embedding exports: `--export-embeddings`
- embedding plots: `--plot-k --plot-dir`

Example:

```bash
uv run python main.py use-rnn --token king --similar king --top-k 10
```

## Artifacts and Logs

Training writes timestamped outputs by default:

- checkpoints in `artifacts/...`
- metrics JSON in `artifacts/...`
- run logs in `logs/...`

Training progress behavior:

- Per-batch progress bars are shown in the terminal during training/validation/testing.
- Logs only store run metadata and epoch-level summaries (batch bar updates are not recorded).

## Expected Runtime and Memory

These are rough ranges for this codebase and depend heavily on hyperparameters (`context_size`, `embedding_dim`, `hidden_dim`, batch size), storage speed, and hardware.

| Dataset | Scale (relative) | Typical wall time (single run) | VRAM/RAM profile |
|---|---|---|---|
| PTB | Small | Minutes to ~1 hour | Low; works on CPU or small GPU |
| WikiText-2 | Medium | ~30 minutes to a few hours | Moderate; usually fine on a single consumer GPU |
| WikiText-103 | Large | Many hours to multi-day | High; often requires reduced batch size and careful tuning |

Practical guidance:

- Start on PTB to debug pipeline and hyperparameters quickly.
- Move to WikiText-2 for model comparison with manageable cost.
- Use WikiText-103 only after configs are stable.
- If you hit OOM, reduce `--batch-size` first, then `--embedding-dim` / `--hidden-dim`.

## Project Plan

This project roadmap is to progress from traditional sequence models to modern variants in clear stages:

1. Traditional baselines:
- N-gram-inspired neural LM (NPLM)
- Vanilla RNN LM
- LSTM LM

2. Improved recurrent variants:
- GRU and deeper recurrent stacks
- Better regularization and optimization strategies
- More systematic ablations across dataset scales

3. Attention-era models:
- Seq2Seq with attention
- Stronger scaling and training recipes

4. Modern LLM-aligned workflows:
- Efficient fine-tuning approaches
- Better evaluation suites and robustness checks
- Reproducible experiment tracking and model comparison reports

## Notes

- NPLM is intended as the baseline in this repo.
- For large corpora (WikiText-103), prefer `--dataset text-files` with explicit split paths.

Questions/comments: shekharp.erau@gmail.com
