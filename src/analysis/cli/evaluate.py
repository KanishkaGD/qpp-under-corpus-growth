import os
import time
from typing import Dict, List

import click

from analysis.config import *

EVT_SAVE_DEPTH = 10000
COHERENCE_TAIL_W = 9000


def _get_model_wrapper(model_name: str):
    """
    Attempts to return the model wrapper used to create embeddings to be evaluated. If the given model is
    unsupported, an error is thrown instead.

    Args:
        model_name: The model to use.

    Returns:
        The model wrapper, if implemented.
    """
    # Lazy-import model wrappers so `analysis --help` is fast and doesn't require
    # importing torch/transformers unless evaluation is actually run.
    from analysis.model_wrappers import (
        E5MultilingualWrapper,
        JinaV3Wrapper,
        SnowflakeWrapper,
        BGEWrapper,
        MxBAIWrapper,
    )

    if model_name == "jina":
        return JinaV3Wrapper()
    elif model_name == "e5":
        return E5MultilingualWrapper()
    elif model_name == "snowflake":
        return SnowflakeWrapper()
    elif model_name == "bge":                       # ← add
        return BGEWrapper(                          # sensible defaults
            pretrained_model_name="BAAI/bge-large-en-v1.5",
            batch_size=64,
            use_query_instruction=True,            # recommended for v1.5
            pool_type="avg",
            truncate_dim=None,
        )
    elif model_name == 'mxbai':
        return MxBAIWrapper()
    else:
        raise NotImplementedError(f"Model {model_name} not supported!")


def _get_dataset(dataset_name: str) -> List[str] | Dict[str, Dict[str, int]]:
    """
    Returns the dataset dictionary or list containing the names of the datasets to load.

    Args:
        dataset_name: The name of the dataset.

    Returns:
        The list or dictionary containing the dataset names.
    """
    from analysis.dataset_utils import DATASETS

    if dataset_name in DATASETS.keys():
        return DATASETS[dataset_name]
    else:
        raise NotImplementedError(f"Dataset {dataset_name} not supported!")


@click.command()
@click.argument("model", type=str)
@click.argument("dataset", type=str)
@click.option(
    "--upload-id",
    type=str,
    default=None,
    help=(
        "For local datasets: folder name under temp/<upload-id>/climate_fever_local/<split>/ "
        "(used when dataset=climate_fever_local)."
    ),
)
@click.option(
    "--split",
    "split_name",
    type=str,
    default="test",
    show_default=True,
    help="For local datasets: which split directory to load (e.g., dev/test).",
)
@click.option(
    "--corpus-sizes",
    type=str,
    default=None,
    help=(
        "For local datasets: comma-separated sizes (e.g., 10000,100000). "
        "If omitted for climate_fever_local, defaults to the tier list in dataset_utils.py for that split."
    ),
)
def evaluate(
    model: str,
    dataset: str,
    upload_id: str | None,
    split_name: str,
    corpus_sizes: str | None,
):
    """
    Evaluates retrieval performance for the given dataset.

    Args:
        model: A string representing the name of the embedding model (has to be supported by _get_model_wrapper()).
        dataset: A string representing the name of the dataset (has to be supported by _get_dataset()).
    """
    from analysis.dataset_utils import DATASETS, LOCAL_CLIMATE_FEVER_NAME, load_data
    from analysis.eval_utils import eval_results, search

    embed_model = _get_model_wrapper(model)
    click.echo(f"Loaded model: {embed_model.name}")

    if dataset == LOCAL_CLIMATE_FEVER_NAME:
        if not upload_id:
            raise click.ClickException("--upload-id is required for local datasets")
        sizes: list[int] | None = None
        if corpus_sizes:
            try:
                sizes = [
                    int(s.strip().replace("_", ""))
                    for s in corpus_sizes.split(",")
                    if s.strip()
                ]
            except ValueError as e:
                raise click.ClickException(
                    f"Invalid --corpus-sizes value: {corpus_sizes}"
                ) from e
        else:
            # Default tiers come from dataset_utils so CoRE and Climate-Fever are configured uniformly.
            ds_cfg = DATASETS.get(LOCAL_CLIMATE_FEVER_NAME, {})
            if isinstance(ds_cfg, dict):
                split_sizes = ds_cfg.get(split_name)
                if isinstance(split_sizes, list) and split_sizes:
                    sizes = [int(x) for x in split_sizes]

        run_id = f"{upload_id}/{split_name}"
        click.echo(f"Starting evaluation on dataset {dataset}:{run_id}")
        embed_folder = os.path.join(EMBED_FOLDER, model, dataset, run_id)
        corpora, queries, qrels, qrels_relevant_only = load_data(
            dataset,
            split_name,
            upload_id=upload_id,
            local_base_dir=TEMP_FOLDER,
            corpus_sizes=sizes,
        )
        click.echo(f"EVT_SAVE_DEPTH={EVT_SAVE_DEPTH}")
        start = time.time()
        results, coherence_payload = search(
            embed_model,
            corpora,
            queries,
            max(max(K_VALUES), EVT_SAVE_DEPTH),
            CORPUS_CHUNK_SIZE,
            DIMENSIONALITIES,
            embed_folder,
            return_coherence_payload=True,
            coherence_k=max(K_VALUES) + COHERENCE_TAIL_W,
        )
        end = time.time()
        click.echo(f"Time taken: {end - start:.2f} seconds")

        for corpus_size in sorted(corpora.keys()):
            save_path = os.path.join(RESULTS_FOLDER, model, dataset, run_id)
            eval_results(
                DIMENSIONALITIES,
                K_VALUES,
                corpus_size,
                save_path,
                qrels_relevant_only,
                qrels,
                results,
                coherence_payload=coherence_payload,
                embed_path=embed_folder,
                coherence_k=max(K_VALUES) + COHERENCE_TAIL_W,
                chunk_size=CORPUS_CHUNK_SIZE,
            )
        return

    embed_data = _get_dataset(dataset)
    for data in embed_data:
        click.echo(f"Starting evaluation on dataset {dataset}:{data}")
        embed_folder = os.path.join(EMBED_FOLDER, model, dataset, data)
        corpora, queries, qrels, qrels_relevant_only = load_data(dataset, data)
        click.echo(f"EVT_SAVE_DEPTH={EVT_SAVE_DEPTH}")
        # Evaluate the dataset
        start = time.time()
        results, coherence_payload = search(
            embed_model,
            corpora,
            queries,
            max(max(K_VALUES), EVT_SAVE_DEPTH),
            CORPUS_CHUNK_SIZE,
            DIMENSIONALITIES,
            embed_folder,
            return_coherence_payload=True,
            coherence_k=max(K_VALUES) + COHERENCE_TAIL_W,
        )
        end = time.time()
        click.echo(f"Time taken: {end - start:.2f} seconds")

        # Loop over corpora
        for corpus_size in sorted(corpora.keys()):
            save_path = os.path.join(RESULTS_FOLDER, model, dataset, data)
            eval_results(
                DIMENSIONALITIES,
                K_VALUES,
                corpus_size,
                save_path,
                qrels_relevant_only,
                qrels,
                results,
                coherence_payload=coherence_payload,
                embed_path=embed_folder,
                coherence_k=max(K_VALUES) + COHERENCE_TAIL_W,
                chunk_size=CORPUS_CHUNK_SIZE,
            )
