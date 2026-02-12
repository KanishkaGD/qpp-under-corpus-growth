from collections import defaultdict
from typing import Dict, Tuple

import click

try:
    from datasets import load_dataset  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    load_dataset = None

# CoRE = {
#     "passage": {
#         "pass_core": 10_000,
#         "pass_10k": 10_000,
#         "pass_100k": 100_000,
#         "pass_1M": 1_000_000,
#         "pass_10M": 10_000_000,
#         "pass_100M": 100_000_000,
#     },
#     "document": {
#         "doc_core": 10_000,
#         "doc_10k": 10_000,
#         "doc_100k": 100_000,
#         "doc_1M": 1_000_000,
#         "doc_10M": 10_000_000,
#     },
# }
CoRE = {
    "passage": {
        "pass_core": 10_000,
        "pass_10k": 10_000,
        # "pass_100k": 100_000,
        # "pass_1M": 1_000_000,
        # "pass_10M": 10_000_000,
    }
}

CoRE_NAME = "core"
LOCAL_CLIMATE_FEVER_NAME = "climate_fever_local"

CLIMATE_FEVER_LOCAL = {
    # Default corpus size tiers to evaluate for locally-created Climate-Fever variants.
    # Matches `datasets create-climate-fever --sizes ...` defaults.
    "test": [10_000, 100_000, 1_000_000],
}

DATASETS = {
    CoRE_NAME: CoRE,
    LOCAL_CLIMATE_FEVER_NAME: CLIMATE_FEVER_LOCAL,
}


def _load_local_variants_data(
    *,
    dataset_slug: str,
    upload_id: str,
    split: str,
    base_dir: str,
    corpus_sizes: list[int] | None,
) -> Tuple[defaultdict, Dict[str, str], defaultdict, defaultdict]:
    """
    Loads a locally created dataset from the output of `datasets create-*` variant commands.

    Expected layout:
      {base_dir}/{upload_id}/{dataset_slug}/{split}/
        queries.jsonl
        qrels.jsonl
        corpus_<size>.jsonl
    """
    import json
    from pathlib import Path

    root = Path(base_dir) / upload_id / dataset_slug / split
    queries_path = root / "queries.jsonl"
    qrels_path = root / "qrels.jsonl"

    if not queries_path.exists():
        raise FileNotFoundError(f"Missing queries file: {queries_path}")
    if not qrels_path.exists():
        raise FileNotFoundError(f"Missing qrels file: {qrels_path}")

    qrels = defaultdict(dict)
    with qrels_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            qid = rec.get("query-id")
            cid = rec.get("corpus-id")
            score = rec.get("score")
            if qid is None or cid is None or score is None:
                raise ValueError(f"Invalid qrels record at {qrels_path}:{line_num}")
            score_int = int(score)
            if score_int <= 0:
                continue
            qrels[str(qid)][str(cid)] = score_int

    queries: Dict[str, str] = {}
    with queries_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            qid = rec.get("_id")
            text = rec.get("text")
            if qid is None or text is None:
                raise ValueError(f"Invalid query record at {queries_path}:{line_num}")
            if str(qid) in qrels:
                queries[str(qid)] = str(text)

    corpus_files: list[tuple[int, Path]] = []
    if corpus_sizes:
        for size in corpus_sizes:
            corpus_files.append((int(size), root / f"corpus_{int(size)}.jsonl"))
    else:
        for p in sorted(root.glob("corpus_*.jsonl")):
            if p.stem == "corpus_core":
                continue
            try:
                size = int(p.stem.split("_", 1)[1])
            except Exception:
                continue
            corpus_files.append((size, p))

    if not corpus_files:
        raise FileNotFoundError(
            f"No corpus files found under {root} (expected corpus_<size>.jsonl)"
        )

    corpora = defaultdict(dict)
    for corpus_size, corpus_path in corpus_files:
        if not corpus_path.exists():
            raise FileNotFoundError(f"Missing corpus file: {corpus_path}")
        with corpus_path.open("r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cid = rec.get("_id")
                if cid is None:
                    raise ValueError(f"Invalid corpus record at {corpus_path}:{line_num}")
                corpora[corpus_size][str(cid)] = {
                    "title": str(rec.get("title", "")),
                    "text": str(rec.get("text", "")),
                }
        click.echo(
            f"Loaded {len(corpora[corpus_size])} documents for corpus of size {corpus_size}"
        )

    return corpora, queries, qrels, qrels


def _load_core_data(
    dataset_sub_corpus: str,
) -> Tuple[defaultdict, Dict[str, str], defaultdict, defaultdict]:
    """
    Loads the corpus, queries and qrels of the given CoRE dataset (passage or document) from the corresponding
    huggingface repo for all specified dataset sizes, i.e. 10k, 100k, 1M etc.

    Args:
        dataset_sub_corpus: The CoRE dataset to load, i.e., passage or document.

    Returns:
        The loaded corpus, queries, qrels and relevant qrels.
    """
    if load_dataset is None:
        raise ModuleNotFoundError(
            "Missing optional dependency 'datasets'. Install it to load CoRE from Hugging Face."
        )
    # Load queries dataset
    dataset_queries = load_dataset("anonymousaccount/CoRE", "queries")["test"]

    # Load the qrels dataset
    dataset_qrels = load_dataset("anonymousaccount/CoRE", "qrels")[dataset_sub_corpus]

    # Transform the datasets
    qrels = defaultdict(dict)
    for q in dataset_qrels:
        query_id = q["query-id"]
        corpus_id = q["corpus-id"]
        qrels[query_id][corpus_id] = q["type"]

    queries = {q["_id"]: q["text"] for q in dataset_queries if q["_id"] in qrels.keys()}
    click.echo(f"Loaded {len(queries)} queries")

    # Load the corpus datasets
    datasets_corpus = {}
    for split_name in CoRE[dataset_sub_corpus]:
        dataset_corpus = load_dataset("anonymousaccount/CoRE", "corpus")[split_name]
        datasets_corpus[split_name] = dataset_corpus

    # Transform the corpus datasets
    corpora = defaultdict(dict)
    for split_name, dataset_corpus in datasets_corpus.items():
        for d in dataset_corpus:
            corpora[CoRE[dataset_sub_corpus][split_name]][d["_id"]] = {
                "title": d["title"],
                "text": d["text"],
            }
    for corpus_size in corpora:
        click.echo(
            f"Loaded {len(corpora[corpus_size])} documents for corpus of size {corpus_size}"
        )

    # Simplify qrels
    qrels_relevant_only = defaultdict(dict)
    for qid in qrels:
        for docid in qrels[qid]:
            if qrels[qid][docid] == "relevant":
                qrels_relevant_only[qid][docid] = 1

    return corpora, queries, qrels, qrels_relevant_only


def load_data(
    dataset_name: str,
    dataset_sub_corpus: str,
    *,
    upload_id: str | None = None,
    local_base_dir: str = "temp",
    corpus_sizes: list[int] | None = None,
):
    """
    Loads the data for the given dataset and returns corpus, queries and qrels.

    Args:
        dataset_name: The name of the dataset to load.
        dataset_sub_corpus: The specific sub-corpus to load.
        upload_id: Required for climate_fever_local; folder name under `temp/`.
        local_base_dir: Base directory containing local outputs (default: temp).
        corpus_sizes: Optional list of corpus sizes to load for climate_fever_local.

    Returns:
        The loaded corpus, queries and qrels.
    """
    if dataset_name == CoRE_NAME:
        return _load_core_data(dataset_sub_corpus)
    elif dataset_name == LOCAL_CLIMATE_FEVER_NAME:
        if not upload_id:
            raise ValueError("upload_id is required when loading climate_fever_local")
        try:
            return _load_local_variants_data(
                dataset_slug=LOCAL_CLIMATE_FEVER_NAME,
                upload_id=upload_id,
                split=dataset_sub_corpus,
                base_dir=local_base_dir,
                corpus_sizes=corpus_sizes,
            )
        except FileNotFoundError:
            # Backwards compatibility for older local outputs.
            return _load_local_variants_data(
                dataset_slug="climate-fever",
                upload_id=upload_id,
                split=dataset_sub_corpus,
                base_dir=local_base_dir,
                corpus_sizes=corpus_sizes,
            )
    else:
        raise NotImplementedError(
            f"Cannot load data for unsupported dataset {dataset_name}!"
        )
