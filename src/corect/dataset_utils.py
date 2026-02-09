from collections import defaultdict
from typing import Dict, Tuple

import click

from datasets import load_dataset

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
      #  "pass_100k": 100_000,
        #"pass_1M": 1_000_000,
        #"pass_10M": 10_000_000,
        
    }
}

BEIR = [
    "arguana",
    "climate-fever",
    "cqadupstack-android",
    "cqadupstack-english",
    "cqadupstack-gaming",
    "cqadupstack-gis",
    "cqadupstack-mathematica",
    "cqadupstack-physics",
    "cqadupstack-programmers",
    "cqadupstack-stats",
    "cqadupstack-tex",
    "cqadupstack-unix",
    "cqadupstack-webmasters",
    "cqadupstack-wordpress",
    "dbpedia",
    "fever",
    "fiqa",
    "hotpotqa",
    "msmarco",
    "nfcorpus",
    "nq",
    "quora",
    "scidocs",
    "scifact",
    "touche2020",
    "trec-covid",
]

CoRE_NAME = "core"
BEIR_NAME = "beir"
LOCAL_DBPEDIA_NAME = "dbpedia_local"
LOCAL_CLIMATE_FEVER_NAME = "climate_fever_local"

DATASETS = {CoRE_NAME: CoRE, BEIR_NAME: BEIR, LOCAL_DBPEDIA_NAME: ["dev", "test"]}


def _load_local_beir_variants_data(
    *,
    dataset_slug: str,
    upload_id: str,
    split: str,
    base_dir: str,
    corpus_sizes: list[int] | None,
) -> Tuple[defaultdict, Dict[str, str], defaultdict, defaultdict]:
    """
    Loads a locally created BEIR dataset from the output of `core create-*` variant commands.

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


def _load_local_dbpedia_data(
    *,
    upload_id: str,
    split: str,
    base_dir: str,
    corpus_sizes: list[int] | None,
) -> Tuple[defaultdict, Dict[str, str], defaultdict, defaultdict]:
    return _load_local_beir_variants_data(
        dataset_slug="dbpedia",
        upload_id=upload_id,
        split=split,
        base_dir=base_dir,
        corpus_sizes=corpus_sizes,
    )


def _load_beir_data(
    dataset_sub_corpus: str,
) -> Tuple[defaultdict, Dict[str, str], defaultdict, defaultdict]:
    """
    Loads the test or dev split of the given BEIR dataset from the MTEB huggingface repo and returns the corresponding
    corpus, queries and qrels.

    Args:
        dataset_sub_corpus: The name of the BEIR dataset to load.

    Returns:
        The loaded corpus, queries and qrels.
    """
    split = "test" if dataset_sub_corpus not in ["MSMARCO"] else "dev"
    dataset_queries = load_dataset(f"mteb/{dataset_sub_corpus}", "queries")
    dataset_qrels = load_dataset(f"mteb/{dataset_sub_corpus}", "default")
    dataset_corpus = load_dataset(f"mteb/{dataset_sub_corpus}", "corpus")

    if split in dataset_queries:
        dataset_queries = dataset_queries[split]
    if split in dataset_qrels:
        dataset_qrels = dataset_qrels[split]
    if split in dataset_corpus:
        dataset_corpus = dataset_corpus[split]

    # Transform dataset
    qrels = defaultdict(dict)
    for q in dataset_qrels:
        query_id = q["query-id"]
        corpus_id = q["corpus-id"]
        qrels[query_id][corpus_id] = int(q["score"])

    queries = {q["_id"]: q["text"] for q in dataset_queries["queries"]}

    corpora = defaultdict(dict)
    for d in dataset_corpus["corpus"]:
        corpora[dataset_sub_corpus][d["_id"]] = {
            "title": d["title"],
            "text": d["text"],
        }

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
    Loads the data for the given dataset, i.e., CoRE passage/document or one of the BEIR datasets, from HuggingFace and
    returns the corpus, queries and qrels. If the dataset name is invalid, an error is raised.

    Args:
        dataset_name: The name of the dataset to load.
        dataset_sub_corpus: The specific sub-corpus to load.
        upload_id: Required for dbpedia_local; folder name under `temp/`.
        local_base_dir: Base directory containing local outputs (default: temp).
        corpus_sizes: Optional list of corpus sizes to load for dbpedia_local.

    Returns:
        The loaded corpus, queries and qrels.
    """
    if dataset_name == CoRE_NAME:
        return _load_core_data(dataset_sub_corpus)
    elif dataset_name == BEIR_NAME:
        return _load_beir_data(dataset_sub_corpus)
    elif dataset_name == LOCAL_DBPEDIA_NAME:
        if not upload_id:
            raise ValueError("upload_id is required when loading dbpedia_local")
        return _load_local_dbpedia_data(
            upload_id=upload_id,
            split=dataset_sub_corpus,
            base_dir=local_base_dir,
            corpus_sizes=corpus_sizes,
        )
    elif dataset_name == LOCAL_CLIMATE_FEVER_NAME:
        if not upload_id:
            raise ValueError("upload_id is required when loading climate_fever_local")
        return _load_local_beir_variants_data(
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
