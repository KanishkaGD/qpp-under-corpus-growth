import numpy as np
import pytrec_eval
import torch
from corect.qpp import (
    score_entropy,
    iqr_margin_at_k,
    margin_at_k,
    spacing_hmean_at_k,
    combine_margin_spacing_AND,
    slope_out_at_k,
    relevant_at_risk,
    ks_greater_at_k,
    w1_at_k
)
from typing import List, Optional, Dict
# ----------------- knobs (defaults) -----------------
ENT_KS: List[int] = [50, 100, 200]     # (kept for compatibility; see note below)
RISK_KS: List[int] = [100]             # cutoffs to predict stability at (e.g., Recall@100)

# Per-feature windows (easy to tweak / ablate)
MARGIN_L, MARGIN_W     = 50, 400
IQMARGIN_L, IQMARGIN_W = 80, 1000
SPACING_R              = 30
COMBO_L, COMBO_W, COMBO_R, COMBO_ALPHA = 20, 500, 5, 3.0
SLOPE_OFFSET, SLOPE_W  = 10, 110
SHAPE_TOPK             = 1000          # scores used by score_entropy
FULL_TOPK_CAP          = 5000          # cap for full score vector (optional, cosmetic)
STORE_SCORES_TOPK      = 2000   

# ---------------------------------------------------
def count_lines(filepath):
    with open(filepath, "r") as f:
        return sum(1 for _ in f)


def cos_sim(a, b):
    """
    Computes the cosine similarity cos_sim(a[i], b[j]) for all i and j.

    Return:
        Matrix with res[i][j]  = cos_sim(a[i], b[j])
    """
    if not isinstance(a, torch.Tensor):
        a = torch.tensor(a).float()

    if not isinstance(b, torch.Tensor):
        b = torch.tensor(b).float()

    if len(a.shape) == 1:
        a = a.unsqueeze(0)

    if len(b.shape) == 1:
        b = b.unsqueeze(0)

    a_norm = torch.nn.functional.normalize(a, p=2, dim=1)
    b_norm = torch.nn.functional.normalize(b, p=2, dim=1)
    return torch.mm(a_norm, b_norm.transpose(0, 1))


def dot_score(a: torch.Tensor, b: torch.Tensor):
    """
    Computes the dot-product dot_prod(a[i], b[j]) for all i and j.

    Return:
        Matrix with res[i][j]  = dot_prod(a[i], b[j])
    """
    if not isinstance(a, torch.Tensor):
        a = torch.tensor(a)

    if not isinstance(b, torch.Tensor):
        b = torch.tensor(b)

    if len(a.shape) == 1:
        a = a.unsqueeze(0)

    if len(b.shape) == 1:
        b = b.unsqueeze(0)

    return torch.mm(a, b.transpose(0, 1))


def hamming_distance(a: torch.Tensor, b: torch.Tensor):
    """
    Computes the hamming distance between two binary vectors.

    Return:
        Matrix with res[i][j]  = hamming_distance(a[i], b[j])
    """
    if not isinstance(a, torch.Tensor):
        a = torch.tensor(a).float()

    if not isinstance(b, torch.Tensor):
        b = torch.tensor(b).float()

    if len(a.shape) == 1:
        a = a.unsqueeze(0)

    if len(b.shape) == 1:
        b = b.unsqueeze(0)

    return -1 * torch.cdist(a, b, p=1)


def mrr(
    qrels: dict[str, dict[str, int]],
    results: dict[str, dict[str, float]],
    k_values: list[int],
) -> tuple[dict[str, float]]:
    MRR = {}

    for k in k_values:
        MRR[f"MRR@{k}"] = []

    k_max, top_hits = max(k_values), {}

    for query_id, doc_scores in results.items():
        top_hits[query_id] = sorted(
            doc_scores.items(), key=lambda item: item[1], reverse=True
        )[0:k_max]

    for query_id in top_hits:
        query_relevant_docs = {
            doc_id for doc_id in qrels[query_id] if qrels[query_id][doc_id] > 0
        }
        for k in k_values:
            rr = 0
            for rank, hit in enumerate(top_hits[query_id][0:k]):
                if hit[0] in query_relevant_docs:
                    rr = 1.0 / (rank + 1)
                    break
            MRR[f"MRR@{k}"].append(rr)

    return MRR


def _quantize_embeddings(
    embeddings: np.ndarray, cutoffs: list, bit_nums: list
) -> np.ndarray:
    """
    Quantizes the given embeddings to uint8 using the minimum and maximum value per embedding dimension with a value
    range according to the number of bits specified in the respective list. The cutoffs list is used to specify parts of
    the embedding that should be quantized differently, i.e. cutoffs = [512, 1024] and bit_nums = [8, 4] says that the
    first 512 dimensions of each embedding vector should be quantized to a range of 8bits while the next 512 dimensions
    should be quantized to a 4bit range.

    :param embeddings: The embeddings to quantize.
    :param cutoffs: The parts of the embeddings that should be quantized to the same range.
    :param bit_nums: The number of bits indicating the range of the quantized embeddings per cutoff point.
    :return: The quantized embeddings.
    """
    embed_start = 0
    bin_vector = None
    mins = np.min(embeddings, axis=0)
    maxs = np.max(embeddings, axis=0)
    for dim, cutoff in enumerate(cutoffs):
        bit_num = bit_nums[dim]
        sub_embed = embeddings[:, embed_start:cutoff]
        ranges = np.vstack((mins[embed_start:cutoff], maxs[embed_start:cutoff]))
        starts = ranges[0, :]
        steps = (ranges[1, :] - ranges[0, :]) / (2**bit_num - 1)
        sub_embed = ((sub_embed - starts) / steps).numpy().astype(np.uint8)

        if bin_vector is None:
            bin_vector = sub_embed
        else:
            bin_vector = np.concatenate((bin_vector, sub_embed), axis=1)
        embed_start = cutoff
    return bin_vector


def _validate_cutoffs(cutoffs: list, bit_nums: list, max_len: int):
    """
    Validates that the cutoffs and bit_nums lists are of the same length and contain valid numbers.

    :param cutoffs: The cutoff points in the embedding vector.
    :param bit_nums: The number of bits to use per cutoff point.
    """
    assert len(cutoffs) == len(bit_nums)
    last_dim = 0
    for idx, cutoff in enumerate(cutoffs):
        if cutoff <= last_dim:
            raise ValueError(
                f"Illegal cutoff point {cutoff} smaller than minimum allowed dimension {last_dim}!"
            )
        elif cutoff > max_len:
            raise ValueError(
                f"Illegal cutoff point {cutoff} bigger than the maximum allowed dimension {max_len}!"
            )
        elif bit_nums[idx] < 2 or bit_nums[idx] > 8:
            raise ValueError(
                f"Number of bits has to be between 2 and 8 but was {bit_nums[idx]}"
            )


def min_max_quantization(
    embeddings: np.ndarray, cutoffs: list, bit_nums: list
) -> np.ndarray:
    """
    Quantizes embeddings using the minimum and maximum per embedding dimension. The range of the resulting embeddings
    is determined by the number of bits. The cutoff points are used to quantize different parts of the embeddings to
    a different ranges, i.e. cutoffs = [512, 1024] and bit_nums = [8, 4] will quantize the first 512 dimensions to a
    range of 8bits and the next 512 dimensions to a 4bit range.

    :param embeddings: The embeddings to quantize.
    :param cutoffs: The parts of the embeddings that should be quantized to the same range.
    :param bit_nums: The number of bits to use per cutoff point.
    :return: The quantized embeddings.
    """
    max_len = embeddings.shape[1]
    if len(cutoffs) == 0:
        cutoffs = [max_len]
    _validate_cutoffs(cutoffs, bit_nums, max_len)
    return _quantize_embeddings(embeddings, cutoffs, bit_nums)


def threshold_binarization(embeddings: np.ndarray, threshold: float = 0) -> np.ndarray:
    """
    Returns a binary representation of the embeddings based on the given threshold. Everything above the threshold is
    converted to 1 while everything equal to and below is 0.

    :param embeddings: The embeddings to binarize.
    :param threshold: The threshold to use.
    :return: The binarized embeddings.
    """
    return np.packbits(embeddings > threshold).reshape(embeddings.shape[0], -1)


def evaluate_results(
    qrels: Dict[str, Dict[str, int]],
    results: Dict[str, Dict[str, float]],
    k_values: List[int],
    return_per_query: bool = False,
):
    """
    Returns:
      If return_per_query=False:
        ndcg, _map, recall, precision, _mrr
      If return_per_query=True:
        ndcg, _map, recall, precision, _mrr, per_query  (dict per qid)
    """
    # Containers
    all_ndcgs = {f"NDCG@{k}": [] for k in k_values}
    all_aps   = {f"MAP@{k}": []  for k in k_values}
    all_rec   = {f"Recall@{k}": [] for k in k_values}
    all_prec  = {f"P@{k}": [] for k in k_values}
    per_query = {} if return_per_query else None

    # Precompute top@k_max for metrics and feature extraction
    k_max = max(k_values)
    top_hits = {
        qid: sorted(sc.items(), key=lambda x: x[1], reverse=True)[:k_max]
        for qid, sc in results.items()
    }

    # TREC eval
    map_string       = "map_cut." + ",".join(map(str, k_values))
    ndcg_string      = "ndcg_cut." + ",".join(map(str, k_values))
    recall_string    = "recall." + ",".join(map(str, k_values))
    precision_string = "P." + ",".join(map(str, k_values))
    evaluator = pytrec_eval.RelevanceEvaluator(
        qrels, {map_string, ndcg_string, recall_string, precision_string}
    )
    trec_scores = evaluator.evaluate(results)

    # Aggregate per-k metrics
    for qid, qscore in trec_scores.items():
        for k in k_values:
            all_ndcgs[f"NDCG@{k}"].append(qscore[f"ndcg_cut_{k}"])
            all_aps[f"MAP@{k}"].append(qscore[f"map_cut_{k}"])
            all_rec[f"Recall@{k}"].append(qscore[f"recall_{k}"])
            all_prec[f"P@{k}"].append(qscore[f"P_{k}"])

        # Per-query bundle (optional)
        if per_query is not None:
            pq = {}

            # Per-k direct metrics
            for k in k_values:
                rec = qscore[f"recall_{k}"]
                pq[f"recall_at_{k}"]    = rec
                pq[f"hit_at_{k}"]       = float(rec > 0.0)
                pq[f"ndcg_at_{k}"]      = qscore[f"ndcg_cut_{k}"]
                pq[f"precision_at_{k}"] = qscore[f"P_{k}"]

            # First relevant rank (+ total relevant)
            rel_set = {d for d, v in qrels.get(qid, {}).items() if v > 0}
            first_rank: Optional[int] = None
            for idx, (doc_id, _) in enumerate(top_hits[qid], start=1):
                if doc_id in rel_set:
                    first_rank = idx
                    break
            pq["first_relevant_rank"] = first_rank
            pq["num_relevant"]        = len(rel_set)
            

            # -------- Risk / shape features (around k = RISK_KS) --------
            # Full sorted scores (optionally capped for sanity)
            full_sorted = sorted(results[qid].items(), key=lambda kv: kv[1], reverse=True)
            scores_full = np.array([score for _, score in full_sorted[:FULL_TOPK_CAP]], dtype=float)
            pq[f"scores_top{STORE_SCORES_TOPK}"] = scores_full[:STORE_SCORES_TOPK].astype(float).tolist()

            # Entropy/ease over a fixed top-K (only if you still want it)
            # NOTE: ENT_KS not used in original block for pq; keeping the most useful one:
            if SHAPE_TOPK > 0:
                scores_top = np.array([s for _, s in full_sorted[:SHAPE_TOPK]], dtype=float)
                _, ease = score_entropy(scores_top)
                # Store one representative ease (or loop ENT_KS if needed)
                pq[f"ease_at_{SHAPE_TOPK}"] = ease
            
            ranked_doc_ids_full = [doc_id for (doc_id, _) in full_sorted]

            for kk in RISK_KS:
                # Margin family
                margin   = margin_at_k(scores_full,   k=kk, L=MARGIN_L,   W=MARGIN_W)
                iqm      = iqr_margin_at_k(scores_full, k=kk, L=IQMARGIN_L, W=IQMARGIN_W)
                
                rar = relevant_at_risk(rel_set, ranked_doc_ids_full, k=kk, L=40)
                ks_stat = ks_greater_at_k(scores_full, k=kk, L = MARGIN_L, W = MARGIN_W)
                ws_stat = w1_at_k(scores_full, k=kk, L = MARGIN_L, W = MARGIN_W)
                # Spacing
                spacing  = spacing_hmean_at_k(scores_full, k=kk, R=SPACING_R)

                # Combined (your AND combiner returns dict with 'margin', 'spacing_hm', 'risk')
                combo    = combine_margin_spacing_AND(
                    scores_full, k=kk, L=COMBO_L, W=COMBO_W, R=COMBO_R, alpha=COMBO_ALPHA
                )

                # Slope just outside k (you used k-10 intentionally; keep that behavior)
                slope = slope_out_at_k(scores_full, k=max(1, kk - SLOPE_OFFSET), W=SLOPE_W)

                # Store
                pq[f"margin_at_k{kk}"]        = margin
                pq[f"iq_margin_at_k{kk}"]     = iqm
                pq[f"spacing_at_k{kk}"]       = combo["spacing_hm"]
                pq[f"risk_at_k{kk}"]          = combo["risk"]          # larger=worse (by your combiner)
                pq[f"slope_at_k{kk}"]         = slope
                pq[f"spacing+margin_at_k{kk}"] = 0.5 * spacing + 0.5 * margin
                pq[f"slope+margin_at_k{kk}"]   = 0.5 * slope   + 0.5 * combo["margin"]
                pq[f"rarL_at_k{kk}"] = float(rar)
                pq[f"ks_at_k{kk}"] = ks_stat
                pq[f"ws_at_k{kk}"] = ws_stat

            per_query[qid] = pq
            # ------------------------------------------------------------

    # Averages across queries
    ndcg  = {k: round(sum(v) / len(trec_scores), 5) for k, v in all_ndcgs.items()}
    _map  = {k: round(sum(v) / len(trec_scores), 5) for k, v in all_aps.items()}
    recall= {k: round(sum(v) / len(trec_scores), 5) for k, v in all_rec.items()}
    prec  = {k: round(sum(v) / len(trec_scores), 5) for k, v in all_prec.items()}

    # Per-query MRR lists, then average
    _mrr_lists = mrr(qrels, results, k_values)
    _mrr       = {k: round(sum(v) / len(trec_scores), 5) for k, v in _mrr_lists.items()}

    if return_per_query:
        return ndcg, _map, recall, prec, _mrr, per_query
    else:
        return ndcg, _map, recall, prec, _mrr