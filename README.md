# Provenance and Attribution

This repository is **derived from prior work by other authors** and builds upon an existing codebase.  
The majority of the core architecture, evaluation pipeline, and baseline implementations originate from the upstream project:

- **Upstream repository:** https://github.com/padas-lab-de/CoRECT
- **Original authors/maintainers:** Laura Caspari, Michael Dinzinger


This fork/repository preserves the original structure and intent of the upstream code and extends it with additional experiments, analyses, and modifications by the current maintainers.


# QPP Corpus Growth: Retrieval Evaluation + Diagnostics

This repo contains two CLIs:

- `datasets`: build/prepare dataset artifacts (CoRE builders + local Climate-Fever variants).
- `analysis`: run retrieval evaluation and generate per-query diagnostics + CSV/LaTeX summaries.

## Install Dependencies

There are two ways you can install the dependencies to run the code.

### Using Poetry (recommended)

If you have the [Poetry](https://python-poetry.org/) package manager for Python installed already, you can simply set up everything with:

```console
poetry install
source $(poetry env info --path)/bin/activate
```

After the installation of all dependencies, you will end up in a new shell with a loaded venv. In this shell, you can run the `analysis` and `datasets` commands. You can exit the shell at any time with `exit`.

```console
analysis --help
datasets --help
```

To install new dependencies in an existing poetry environment, you can run the following commands with the shell environment being activated:

```console
poetry lock
poetry install
```

### Using Pip (alternative)

You can also create a venv yourself and use `pip` to install dependencies:

```console
python3 -m venv venv
source venv/bin/activate
pip install .
```

## Quickstart

### 1) Build local Climate-Fever tiers (optional)

If you have the input files under `corpora/climate-fever/`, you can generate nested corpus tiers under `temp/<upload-id>/climate_fever_local/test/`.

```console
datasets create-climate-fever <upload-id> --input-dir corpora/climate-fever --splits test --sizes 10000,100000,1000000
```

### 2) Run evaluation

The evaluation code currently supports CoRE (Hugging Face) and locally created Climate-Fever variants.

```console
# CoRE (loaded from Hugging Face via `datasets` library)
analysis evaluate jina core

# Local Climate-Fever variants (loaded from temp/<upload-id>/climate_fever_local/<split>/)
analysis evaluate e5 climate_fever_local --upload-id <upload-id> --split test
```

### Outputs

Aggregate metrics are written under `results/<model>/<dataset>/...` and per-query JSONL is written under:

- `results/<model>/<dataset>/<run_id>/dim=<dim>/per_query/<corpus_size>.jsonl`

where `<run_id>` is the dataset variant (e.g., `pass_core` for CoRE, or `<upload-id>/<split>` for local Climate-Fever).

Per-query JSONL rows contain retrieval metrics (e.g. `recall_at_100`, `ndcg_at_10`) and the QPP predictors used for the paper’s LaTeX tables (e.g. `nqc_at_k100`, `pair_ratio_at_k100`).

## Diagnostics (CSV + LaTeX + Heatmaps)

The `analysis visualize` group provides:

```console
# Batch: correlate per-query measures in BASE against Δ(recall/ndcg) to other sizes.
# Writes CSVs under resources/diagnostics/qpp_delta_corr_batch/ and also a LaTeX table by default.
analysis visualize qpp-delta-corr-batch --results-root results --models e5 --datasets climate_fever_local --dim 1024 --base-size 10000

# Heatmap: per-query Δrecall@k (OTHER - BASE) across sizes
analysis visualize query-delta-heatmap --base <base_per_query>.jsonl --other-dir <per_query_dir> --metric recall --k 100
```


## Development

### Run Code Formatting

```console
isort .
black .
```

