import heapq
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional

import click
import numpy as np
import torch

from corect.compression_registry import COMPRESSION_METHODS, add_compressions
from corect.model_wrappers import AbstractModelWrapper
from corect.quantization.BinaryCompression import BinaryCompression
from corect.utils import cos_sim, evaluate_results, hamming_distance
from corect.qpp import (
    a_pair_ratio,
    a_pair_ratio_original,
    ac_embs,
    pair_ratio,
    pair_ratio_original,
    wand_embs,
    wd_embs,
)


def search(
    model: AbstractModelWrapper,
    corpora: Dict[str, Dict[str, Dict[str, str]]],
    queries: Dict[str, str],
    top_k: int,
    chunk_size: int,
    dimensionalities: List[int],
    save_path: str = None,
    encode_kwargs: Dict[str, Any] = {},
    return_coherence_payload: bool = False,
    coherence_k: int = 100,
) -> Dict[str, Dict[str, Dict[str, Dict[str, float]]]] | tuple[
    Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    Dict[str, Dict[int, Dict[str, Dict[str, Dict[str, Any]]]]],
]:
    """
    Search for the top-k documents for each query in the corpus.
    """
    # Initialize results dict
    add_compressions()
    query_ids = list(queries.keys())
    corpus_sizes = sorted(corpora.keys())
    results = {}
    result_heaps = defaultdict(dict)
    coherence_heaps = defaultdict(dict) if return_coherence_payload else None
    dimensionalities = sorted(dimensionalities, reverse=True)
    coherence_k = max(2, int(coherence_k))
    for dimensionality in dimensionalities:
        for quantization_name in COMPRESSION_METHODS.keys():
            for corpus_size in corpus_sizes:
                results[corpus_size] = results.get(corpus_size, defaultdict(dict))
                results[corpus_size][dimensionality][quantization_name] = {
                    qid: {} for qid in query_ids
                }
                if return_coherence_payload:
                    coherence_heaps.setdefault(corpus_size, {}).setdefault(dimensionality, {})[
                        quantization_name
                    ] = {qid: [] for qid in query_ids}

            # Initialize one heaps dict for all corpus sizes
            result_heaps[dimensionality][quantization_name] = {
                qid: [] for qid in query_ids
            }  # Keep only the top-k docs for each query

    # Embed queries or load saved embeddings:
    loaded_queries = False
    if save_path:
        try:
            query_embeddings = np.load(os.path.join(save_path, "queries.npy"))
            click.echo(f"Loaded query embeddings at {save_path}")
            loaded_queries = True
        except OSError:
            click.echo(f"Could not find any query embeddings at {save_path}.")

    if not loaded_queries:
        queries = [queries[qid] for qid in queries]
        query_embeddings = model.encode_queries(
            queries,
            **encode_kwargs,
        )

        if save_path:
            os.makedirs(save_path, exist_ok=True)
            np.save(os.path.join(save_path, "queries.npy"), query_embeddings)

    # Loop over corpora
    for corpus_size in corpus_sizes:
        click.echo(f"Encoding corpus of size {corpus_size}...")

        # Embed corpus
        corpus = corpora[corpus_size]
        corpus_ids = list(corpus.keys())
        corpus_ids = sorted(corpus_ids)
        corpus = [corpus[cid] for cid in corpus_ids]

        # Encoding corpus in batches... Warning: This might take a while!
        iterator = range(0, len(corpus), chunk_size)

        for batch_num, corpus_start_idx in enumerate(iterator):
            loaded_corpus = False
            if save_path:
                try:
                    sub_corpus_embeddings = np.load(
                        os.path.join(
                            save_path, str(corpus_size), f"corpus_batch_{batch_num}.npy"
                        )
                    )
                    click.echo(
                        f"Loaded corpus embeddings for batch {batch_num+ 1}/{len(iterator)} at {save_path}"
                    )
                    loaded_corpus = True
                except OSError:
                    click.echo(
                        f"Could not find any corpus embeddings for batch {batch_num + 1} at {save_path}."
                    )

            if not loaded_corpus:
                click.echo(f"Encoding Batch {batch_num + 1}/{len(iterator)}...")
                corpus_end_idx = min(corpus_start_idx + chunk_size, len(corpus))

                # Encode chunk of corpus
                sub_corpus_embeddings = model.encode_corpus(
                    corpus[corpus_start_idx:corpus_end_idx],
                    **encode_kwargs,
                )

                if save_path:
                    os.makedirs(
                        os.path.join(save_path, str(corpus_size)), exist_ok=True
                    )
                    np.save(
                        os.path.join(
                            save_path, str(corpus_size), f"corpus_batch_{batch_num}.npy"
                        ),
                        sub_corpus_embeddings,
                    )

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()    

            # Loop over all quantizations and dimensions
            for quantization_name, quantization in COMPRESSION_METHODS.items():
                query_embeds, corpus_embeds = None, None
                for dimensionality in dimensionalities:
                    # Quantize the embeddings
                    if query_embeds is None or corpus_embeds is None:
                        query_embeds = quantization.compress(
                            query_embeddings[:, :dimensionality]
                        )
                        corpus_embeds = quantization.compress(
                            sub_corpus_embeddings[:, :dimensionality]
                        )

                    _query_embeddings = query_embeds[:, :dimensionality].copy()
                    _sub_corpus_embeddings = corpus_embeds[:, :dimensionality].copy()

                    # Use cosine similarity for quantized embeddings, hamming distance for binarized
                    if not isinstance(quantization, BinaryCompression):
                        similarity_scores = cos_sim(
                            _query_embeddings, _sub_corpus_embeddings
                        )
                    else:
                        similarity_scores = hamming_distance(
                            _query_embeddings, _sub_corpus_embeddings
                        )

                    # Check for NaN values
                    assert torch.isnan(similarity_scores).sum() == 0

                    # Get top-k values
                    similarity_scores_top_k_values, similarity_scores_top_k_idx = (
                        torch.topk(
                            similarity_scores,
                            min(
                                top_k + 1,
                                (
                                    len(similarity_scores[1])
                                    if len(similarity_scores) > 1
                                    else len(similarity_scores[-1])
                                ),
                            ),
                            dim=1,
                            largest=True,
                        )
                    )
                    similarity_scores_top_k_values = (
                        similarity_scores_top_k_values.cpu().tolist()
                    )
                    similarity_scores_top_k_idx = (
                        similarity_scores_top_k_idx.cpu().tolist()
                    )

                    for query_itr in range(len(query_embeddings)):
                        query_id = query_ids[query_itr]
                        for sub_corpus_id, score in zip(
                            similarity_scores_top_k_idx[query_itr],
                            similarity_scores_top_k_values[query_itr],
                        ):
                            corpus_id = corpus_ids[corpus_start_idx + sub_corpus_id]
                            if (
                                len(
                                    result_heaps[dimensionality][quantization_name][
                                        query_id
                                    ]
                                )
                                < top_k
                            ):
                                # Push item on the heap
                                heapq.heappush(
                                    result_heaps[dimensionality][quantization_name][
                                        query_id
                                    ],
                                    (score, corpus_id),
                                )
                            else:
                                # If item is larger than the smallest in the heap, push it on the heap then pop the smallest element
                                heapq.heappushpop(
                                    result_heaps[dimensionality][quantization_name][
                                        query_id
                                    ],
                                    (score, corpus_id),
                                )
                            if return_coherence_payload:
                                payload_heap = coherence_heaps[corpus_size][dimensionality][quantization_name][query_id]
                                global_index = corpus_start_idx + int(sub_corpus_id)
                                item = (score, corpus_id, global_index)
                                if len(payload_heap) < coherence_k:
                                    heapq.heappush(payload_heap, item)
                                else:
                                    heapq.heappushpop(payload_heap, item)

        for dimensionality in dimensionalities:
            for quantization_name in COMPRESSION_METHODS.keys():
                for qid in result_heaps[dimensionality][quantization_name]:
                    for score, corpus_id in result_heaps[dimensionality][
                        quantization_name
                    ][qid]:
                        results[corpus_size][dimensionality][quantization_name][qid][
                            corpus_id
                        ] = score

    if not return_coherence_payload:
        return results

    qid_to_row = {qid: i for i, qid in enumerate(query_ids)}
    coherence_payload: Dict[str, Dict[int, Dict[str, Dict[str, Dict[str, Any]]]]] = {}
    for corpus_size in corpus_sizes:
        coherence_payload[corpus_size] = {}
        for dimensionality in dimensionalities:
            coherence_payload[corpus_size][dimensionality] = {}
            for quantization_name in COMPRESSION_METHODS.keys():
                coherence_payload[corpus_size][dimensionality][quantization_name] = {}
                for qid, heap_items in coherence_heaps[corpus_size][dimensionality][quantization_name].items():
                    ranked = sorted(heap_items, key=lambda x: x[0], reverse=True)
                    coherence_payload[corpus_size][dimensionality][quantization_name][qid] = {
                        "query_row": int(qid_to_row.get(qid, -1)),
                        "doc_ids": [doc_id for _, doc_id, _ in ranked],
                        "doc_indices": [int(idx) for _, _, idx in ranked],
                    }
    return results, coherence_payload


def rc(
    qrels: dict[str, dict[str, int]],
    results: dict[str, dict[str, float]],
    k_values: list[int],
) -> tuple[dict[str, float]]:
    """
    Compute the Relevance Composition (RC) score for each query.

    Relevance composition @ k yields the proportion of retrieved documents that are
    relevant, distractors, and randoms among the top-ranked results.
    """
    RC = {}

    k_max, top_hits = max(k_values), {}
    for query_id, doc_scores in results.items():
        top_hits[query_id] = sorted(
            doc_scores.items(), key=lambda item: item[1], reverse=True
        )[0:k_max]

    query_relevant_docs = defaultdict(set)
    query_distractor_docs = defaultdict(set)
    for query_id in qrels:
        for doc_id in qrels[query_id]:
            if qrels[query_id][doc_id] == "relevant":
                query_relevant_docs[query_id].add(doc_id)
            elif qrels[query_id][doc_id] == "distractor":
                query_distractor_docs[query_id].add(doc_id)

    for k in k_values:
        relevant_count = 0
        distractor_count = 0
        for query_id in top_hits:
            for rank, hit in enumerate(top_hits[query_id][0:k]):
                if hit[0] in query_relevant_docs[query_id]:
                    relevant_count += 1
                elif hit[0] in query_distractor_docs[query_id]:
                    distractor_count += 1
        RC[f"RC@{k}"] = {
            "relevant": round(relevant_count / len(top_hits), 5),
            "distractor": round(distractor_count / len(top_hits), 5),
        }

    return RC


def eval_results(
    dimensionalities: List[int],
    k_values: List[int],
    corpus_size: int | str,
    save_path: str,
    qrels_relevant_only: defaultdict,
    qrels: Optional[defaultdict],
    results: dict,
    coherence_payload: Optional[Dict[str, Dict[int, Dict[str, Dict[str, Dict[str, Any]]]]]] = None,
    embed_path: str | None = None,
    coherence_k: int | None = None,
    chunk_size: int | None = None,
):
    for dimensionality in dimensionalities:
        for quantization in COMPRESSION_METHODS.keys():
            click.echo(
                f"Evaluating corpus {corpus_size}, dimensionality {dimensionality} and quantization {quantization}"
            )

            # Evaluate the results
            # was: ndcg, _map, recall, precision, mrr = evaluate_results(...)
            ndcg, _map, recall, precision, mrr, per_query = evaluate_results(
                qrels_relevant_only.copy(),
                results[corpus_size][dimensionality][quantization],
                k_values,
                return_per_query=True,   # <-- request per-query
                coherence_data=None,
            )

            # Coherence metrics (pair_ratio / a_pair_ratio) computed on-the-fly from saved embeddings.
            if coherence_payload is not None and embed_path is not None and chunk_size is not None:
                cohort = (
                    coherence_payload.get(corpus_size, {})
                    .get(dimensionality, {})
                    .get(quantization, {})
                )
                if isinstance(cohort, dict) and cohort:
                    try:
                        query_raw = np.load(os.path.join(embed_path, "queries.npy"))
                    except OSError:
                        query_raw = None

                    quant_obj = COMPRESSION_METHODS.get(quantization)
                    if query_raw is not None and quant_obj is not None:
                        # Load corpus batches lazily as needed.
                        batch_cache: Dict[int, np.ndarray] = {}
                        def get_rows(indices: List[int]) -> np.ndarray:
                            rows = []
                            for gi in indices:
                                bnum = int(gi) // int(chunk_size)
                                off = int(gi) % int(chunk_size)
                                if bnum not in batch_cache:
                                    batch_cache[bnum] = np.load(
                                        os.path.join(embed_path, str(corpus_size), f"corpus_batch_{bnum}.npy")
                                    )
                                if off >= batch_cache[bnum].shape[0]:
                                    return np.asarray([], dtype=float)
                                rows.append(batch_cache[bnum][off])
                            return np.asarray(rows)

                        # How many docs are needed for coherence blocks: max(k_values)+w.
                        need_k = max(k_values)
                        need_w = int(coherence_k) - int(need_k) if coherence_k is not None else 0
                        if need_w < 0:
                            need_w = 0

                        for qid, pq in per_query.items():
                            payload = cohort.get(qid)
                            if not isinstance(payload, dict):
                                continue
                            doc_idx = payload.get("doc_indices")
                            q_row = payload.get("query_row")
                            if not isinstance(q_row, int) or q_row < 0:
                                continue
                            if not isinstance(doc_idx, list) or len(doc_idx) < (need_k + max(1, need_w)):
                                continue

                            if q_row >= query_raw.shape[0]:
                                continue

                            q_vec = query_raw[q_row : q_row + 1, :dimensionality]
                            d_raw = get_rows(doc_idx[: (need_k + max(1, need_w))])
                            if d_raw.size == 0:
                                continue
                            d_vec = d_raw[:, :dimensionality]

                            q_comp = quant_obj.compress(q_vec).astype(float).ravel()
                            d_comp = quant_obj.compress(d_vec).astype(float)

                            # Original (paper-style) pairRatio uses two cutoffs within a fixed depth k.
                            # Store once per query (not parameterized by kk).
                            if d_comp.shape[0] >= 100:
                                pq["pair_ratio_original"] = pair_ratio_original(
                                    d_comp,
                                    tau_i=20,
                                    tau_j=80,
                                    k=100,
                                )
                                pq["a_pair_ratio_original"] = a_pair_ratio_original(
                                    q_comp,
                                    d_comp,
                                    tau_i=20,
                                    tau_j=80,
                                    k=100,
                                )

                            # Compute at k=10 and k=100 if present in utils RISK_KS.
                            for kk in (10, 100):
                                if kk > need_k:
                                    continue
                                pq[f"pair_ratio_at_k{kk}"] = pair_ratio(d_comp, k=kk, w=max(1, need_w))
                                pq[f"a_pair_ratio_at_k{kk}"] = a_pair_ratio(q_comp, d_comp, k=kk, w=max(1, need_w))
                                # Fill embedding-based coherence measures if possible. These will otherwise remain NaN
                                # because `evaluate_results(..., coherence_data=None)` cannot compute them.
                                scores_key = next((k for k in pq.keys() if k.startswith("scores_top")), None)
                                if scores_key is not None:
                                    try:
                                        scores_vec = np.asarray(pq.get(scores_key), dtype=float)
                                    except Exception:
                                        scores_vec = None
                                    if scores_vec is not None and scores_vec.size >= kk and d_comp.shape[0] >= kk:
                                        pq[f"ac_embs_at_k{kk}"] = ac_embs(
                                            scores_vec[:kk],
                                            d_comp[:kk],
                                        )
                                        pq[f"wand_embs_at_k{kk}"] = wand_embs(
                                            d_comp[:kk],
                                        )
                                        pq[f"wd_embs_at_k{kk}"] = wd_embs(
                                            d_comp[:kk],
                                        )

            scores = {
                **{f"ndcg_at_{k.split('@')[1]}": v for (k, v) in ndcg.items()},
                **{f"map_at_{k.split('@')[1]}": v for (k, v) in _map.items()},
                **{f"recall_at_{k.split('@')[1]}": v for (k, v) in recall.items()},
                **{
                    f"precision_at_{k.split('@')[1]}": v for (k, v) in precision.items()
                },
                **{f"mrr_at_{k.split('@')[1]}": v for (k, v) in mrr.items()},
            }

            # Custom evaluation
            if qrels:
                _rc = rc(
                    qrels,
                    results[corpus_size][dimensionality][quantization],
                    k_values,
                )
                for k, v in _rc.items():
                    scores[f"rc_at_{k.split('@')[1]}"] = v

            click.echo(f"NDCG@10: {scores['ndcg_at_10']}")

            # --------- NEW: save per-query JSONL next to aggregates ---------
            per_query_dir = os.path.join(
                save_path, f"dim={dimensionality}", f"q={quantization}", "per_query"
            )
            os.makedirs(per_query_dir, exist_ok=True)
            per_query_path = os.path.join(per_query_dir, f"{corpus_size}.jsonl")

            with open(per_query_path, "w") as f:
                for qid, pq in per_query.items():
                    # pq already has recall_at_{k}, hit_at_{k}, ndcg_at_{k}, precision_at_{k}
                    # for every k in k_values, plus first_relevant_rank & num_relevant
                    record = {"query_id": qid, **pq}
                    f.write(json.dumps(record) + "\n")
            # ---------------------------------------------------------------
