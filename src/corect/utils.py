import pytrec_eval
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Optional, Dict
import numpy as np

from corect.qpp import (
  
    w1_at_k,
    pair_ratio,
    a_pair_ratio,
    pair_ratio_original,
    a_pair_ratio_original,
    ac_embs,
    wand_embs,
    wd_embs,
    integral_evt_safety,
    robust_integral_safety,
    nqc,
    wig,
    smv,
    rbs,
    rbs_skew,
    sigma_k,
    growth_noise_dropout,
    rsd,
    half_recall_depth,
    k80_recall_depth,
    avg_relevant_rank,
    uef_wig,
    uef_nqc,
    uef_smv,
)
# ----------------- knobs (defaults) -----------------
RISK_KS: List[int] = [10,100]

# Per-feature windows
MARGIN_L, MARGIN_W = 100, 9999
SHAPE_TOPK = 1000
FULL_TOPK_CAP = 9995
STORE_SCORES_TOPK = 9000

# EVT Knobs
EVT_WINDOW = 8000
EVT_GROWTH = 1000

# Noise-as-growth dropout knobs
GROWTH_NOISE_W = 2000
GROWTH_NOISE_SIGMA = 0.1
GROWTH_NOISE_TRIALS = 200

# Robust Std Dev (bootstrap) knobs
RSD_TRIALS = 200
RSD_SEED = 0

# UEF (score perturbation) knobs
UEF_TRIALS = 50
UEF_SIGMA = 0.01
UEF_SEED = 0

# Rank-biased score (RBS) knobs
RBS_P = 0.99

# PairRatio knobs (top 1..k vs tail k+1..k+w)
# Large values make evaluation much slower because we must retain k+PAIR_W doc embeddings per query.
PAIR_W = 9000
PAIR_SIM = "cosine"

# Original (paper-style) PairRatio knobs (top 1..tau_i vs bottom tau_j..k within depth k)
# These are hyperparameters in the original formulation; adjust as needed.
PAIR_ORIG_TAU_I = 20
PAIR_ORIG_TAU_J = 80
PAIR_ORIG_K = 100


# ----------------- Plotting Helper -----------------
def plot_score_distributions(
    results: Dict[str, Dict[str, float]], 
    output_path: str = "score_distributions.png",
    model_name: str = "Model",
    k: int = 100,
):
    """
    Generates a diagnostic plot of the score distributions.
    1. Average Score Curve (Top 1000)
    2. Tail Histogram (Rank k+)
    """
    print(f"Generating score distribution plot for {len(results)} queries...")
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    all_curves = []
    all_tails = []

    # Collect data from all queries
    for qid, doc_scores in results.items():
        # Sort scores descending
        scores = sorted(doc_scores.values(), reverse=True)
        scores = np.array(scores, dtype=float)
        n = len(scores)

        # 1. Curve Data (Top 1000)
        curve_len = 1000
        if n >= curve_len:
            all_curves.append(scores[:curve_len])
        elif n > 0:
            # Pad with NaN if shorter
            curve = np.full(curve_len, np.nan, dtype=float)
            curve[:n] = scores
            all_curves.append(curve)

        # 2. Tail Data (from k to end) – RAW scores
        if n > k + 10:  # need some data beyond k
            all_tails.extend(scores[k:])  # all docs below rank k

    # --- Plot 1: Average Score Curve ---
    if all_curves:
        all_curves_arr = np.array(all_curves)  # shape: [num_queries, 1000]
        avg_curve = np.nanmean(all_curves_arr, axis=0)
        x_ranks = np.arange(1, len(avg_curve) + 1)
        
        axes[0].plot(
            x_ranks, 
            avg_curve, 
            linewidth=2.5, 
            label=f"{model_name} Avg"
        )
        
        # Mark the cutoff at rank k
        if k <= len(avg_curve):
            cutoff_val = avg_curve[k - 1]
            axes[0].scatter(
                [k], 
                [cutoff_val], 
                color='red', 
                s=80, 
                zorder=5, 
                label=f"Cutoff (k={k})"
            )
            axes[0].axvline(x=k, linestyle='--', alpha=0.5)
        
        axes[0].set_title("Average Top-1000 Score Curve", fontsize=14, fontweight='bold')
        axes[0].set_xlabel("Rank", fontsize=12)
        axes[0].set_ylabel("Similarity Score", fontsize=12)
        axes[0].legend()
        axes[0].grid(True, linestyle=":", alpha=0.6)

    # --- Plot 2: Tail Noise Histogram (RAW scores from k to end) ---
    if all_tails:
        all_tails_arr = np.array(all_tails, dtype=float)

        # Raw-score histogram (no normalization other than binning)
        axes[1].hist(
            all_tails_arr,
            bins=50,
            alpha=0.6,
            edgecolor="black"
        )
        axes[1].set_title(f"Tail Noise Distribution (Rank ≥ {k})", fontsize=14, fontweight='bold')
        axes[1].set_xlabel("Raw Score", fontsize=12)
        axes[1].set_ylabel("Count", fontsize=12)
        
        # Add raw-score stats to the plot for context
        mu = float(np.mean(all_tails_arr))
        axes[1].axvline(mu, linestyle='--', label=f"Mean: {mu:.4f}")
        
        axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Plot saved to: {output_path}")


# ----------------- Helper Functions -----------------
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
    plot_distributions: bool = True,  # <--- New Flag
    plot_name: str = "score_distributions.png",
    coherence_data: Optional[Dict[str, Dict[str, object]]] = None,
):
    """
    Evaluates results and optionally plots score distributions.
    """
    
    
    if plot_distributions:
        plot_score_distributions(results, output_path=plot_name)
    # Containers
    all_ndcgs = {f"NDCG@{k}": [] for k in k_values}
    all_aps = {f"MAP@{k}": [] for k in k_values}
    all_rec = {f"Recall@{k}": [] for k in k_values}
    all_prec = {f"P@{k}": [] for k in k_values}
    per_query = {} if return_per_query else None

    # Precompute top@k_max for metrics and feature extraction
    k_max = max(k_values)
    top_hits = {
        qid: sorted(sc.items(), key=lambda x: x[1], reverse=True)[:k_max]
        for qid, sc in results.items()
    }

    # TREC eval
    map_string = "map_cut." + ",".join(map(str, k_values))
    ndcg_string = "ndcg_cut." + ",".join(map(str, k_values))
    recall_string = "recall." + ",".join(map(str, k_values))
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

        if per_query is not None:
            pq = {}

            # Per-k direct metrics
            for k in k_values:
                rec = qscore[f"recall_{k}"]
                pq[f"recall_at_{k}"] = rec
                pq[f"hit_at_{k}"] = float(rec > 0.0)
                pq[f"ndcg_at_{k}"] = qscore[f"ndcg_cut_{k}"]
                pq[f"precision_at_{k}"] = qscore[f"P_{k}"]

            # First relevant rank (+ total relevant)
            rel_set = {d for d, v in qrels.get(qid, {}).items() if v > 0}
            first_rank: Optional[int] = None
            for idx, (doc_id, _) in enumerate(top_hits[qid], start=1):
                if doc_id in rel_set:
                    first_rank = idx
                    break
            pq["first_relevant_rank"] = first_rank
            pq["num_relevant"] = len(rel_set)
            pq["k50_at_100"] = half_recall_depth(
                rel_set,
                [doc_id for doc_id, _ in top_hits[qid]],
                k_ref=100,
            )
            pq["k80_at_100"] = k80_recall_depth(
                rel_set,
                [doc_id for doc_id, _ in top_hits[qid]],
                k_ref=100,
            )

            # -------- Risk / shape features (around k = RISK_KS) --------
            # Full sorted scores (optionally capped for sanity)
            full_sorted = sorted(
                results[qid].items(), key=lambda kv: kv[1], reverse=True
            )
            scores_full = np.array(
                [score for _, score in full_sorted[:FULL_TOPK_CAP]], dtype=float
            )
            pq[f"scores_top{STORE_SCORES_TOPK}"] = (
                scores_full[:STORE_SCORES_TOPK].astype(float).tolist()
            )

        
            for kk in RISK_KS:
                pq[f"avg_rel_rank_at_k{kk}"] = avg_relevant_rank(
                    rel_set,
                    [doc_id for doc_id, _ in top_hits[qid]],
                    k=kk,
                    normalize=True,
                )

                ws_stat = w1_at_k(scores_full, k=kk, L=MARGIN_L, W=MARGIN_W)

                # Slope

                proj_evt_risk = integral_evt_safety(
                    scores_full, k=kk
                )
                rob_evt_risk = robust_integral_safety(
                    scores_full,
                    k=kk,
                    confusion_buffer=100,
                    noise_window=EVT_WINDOW,
                    growth_factor=EVT_GROWTH,
                )

                nqc_value = nqc(
                    scores_full,
                    k=kk,
                )

                wig_value = wig(
                    scores_full,
                    k=kk,
                )

                sigma_k_value = sigma_k(
                    scores_full,
                    k=kk,
                )

                smv_value = smv(
                    scores_full,
                    k=kk,
                )

                rbs_value = rbs(
                    scores_full,
                    k=kk,
                    p=RBS_P,
                )

                rbs_skew_value = rbs_skew(
                    scores_full,
                    k=kk,
                    p=RBS_P,
                )

                # uef_wig_value = uef_wig(
                #     scores_full,
                #     k=kk,
                #     trials=UEF_TRIALS,
                #     sigma=UEF_SIGMA,
                #     seed=UEF_SEED,
                # )

                # uef_nqc_value = uef_nqc(
                #     scores_full,
                #     k=kk,
                #     trials=UEF_TRIALS,
                #     sigma=UEF_SIGMA,
                #     seed=UEF_SEED,
                # )

                # uef_smv_value = uef_smv(
                #     scores_full,
                #     k=kk,
                #     trials=UEF_TRIALS,
                #     sigma=UEF_SIGMA,
                #     seed=UEF_SEED,
                # )

                gnd_value = growth_noise_dropout(
                    scores_full,
                    k=kk,
                    W=GROWTH_NOISE_W,
                    sigma=GROWTH_NOISE_SIGMA,
                    trials=GROWTH_NOISE_TRIALS,
                )

                rsd_value = rsd(
                    scores_full,
                    k=kk,
                    trials=RSD_TRIALS,
                    seed=RSD_SEED,
                )

                pair_ratio_value = np.nan
                a_pair_ratio_value = np.nan
                pair_ratio_original_value = np.nan
                a_pair_ratio_original_value = np.nan
                ac_embs_value = np.nan
                wand_embs_value = np.nan
                wd_embs_value = np.nan
                if coherence_data is not None:
                    c = coherence_data.get(qid)
                    if isinstance(c, dict):
                        doc_embs = c.get("doc_embeddings")
                        query_emb = c.get("query_embedding")
                        if doc_embs is not None:
                            doc_embs_arr = np.asarray(doc_embs, dtype=float)
                            pair_ratio_value = pair_ratio(
                                doc_embs_arr,
                                k=kk,
                                w=PAIR_W,
                                sim=PAIR_SIM,
                            )
                            pair_ratio_original_value = pair_ratio_original(
                                doc_embs_arr,
                                tau_i=PAIR_ORIG_TAU_I,
                                tau_j=PAIR_ORIG_TAU_J,
                                k=PAIR_ORIG_K,
                                sim=PAIR_SIM,
                            )
                            # Embedding-only measures at the same top-kk depth.
                            if doc_embs_arr.shape[0] >= kk and scores_full.size >= kk:
                                ac_embs_value = ac_embs(
                                    scores_full[:kk],
                                    doc_embs_arr[:kk],
                                    sim=PAIR_SIM,
                                )
                                wand_embs_value = wand_embs(
                                    doc_embs_arr[:kk],
                                    sim=PAIR_SIM,
                                )
                                wd_embs_value = wd_embs(
                                    doc_embs_arr[:kk],
                                    sim=PAIR_SIM,
                                )
                            if query_emb is not None:
                                a_pair_ratio_value = a_pair_ratio(
                                    np.asarray(query_emb, dtype=float),
                                    doc_embs_arr,
                                    k=kk,
                                    w=PAIR_W,
                                    sim=PAIR_SIM,
                                )
                                a_pair_ratio_original_value = a_pair_ratio_original(
                                    np.asarray(query_emb, dtype=float),
                                    doc_embs_arr,
                                    tau_i=PAIR_ORIG_TAU_I,
                                    tau_j=PAIR_ORIG_TAU_J,
                                    k=PAIR_ORIG_K,
                                    sim=PAIR_SIM,
                                )
                
                # Store

                pq[f"ws_at_k{kk}"] = ws_stat
                pq[f"projected_risk_at_k{kk}"] = proj_evt_risk
                pq[f"robust_risk_at_k{kk}"] = rob_evt_risk
                pq[f"nqc_at_k{kk}"] = nqc_value
                pq[f"wig_at_k{kk}"] = wig_value
                pq[f"sigma_k_at_k{kk}"] = sigma_k_value
                pq[f"smv_at_k{kk}"] = smv_value
                pq[f"rbs_at_k{kk}"] = rbs_value
                pq[f"rbs_skew_at_k{kk}"] = rbs_skew_value
                # pq[f"uef_wig_at_k{kk}"] = uef_wig_value
                # pq[f"uef_nqc_at_k{kk}"] = uef_nqc_value
                # pq[f"uef_smv_at_k{kk}"] = uef_smv_value
                pq[f"growth_noise_dropout_at_k{kk}"] = gnd_value
                pq[f"rsd_at_k{kk}"] = -rsd_value
                pq[f"pair_ratio_at_k{kk}"] = pair_ratio_value
                pq[f"a_pair_ratio_at_k{kk}"] = a_pair_ratio_value
                pq["pair_ratio_original"] = pair_ratio_original_value
                pq["a_pair_ratio_original"] = a_pair_ratio_original_value
                pq[f"ac_embs_at_k{kk}"] = ac_embs_value
                pq[f"wand_embs_at_k{kk}"] = wand_embs_value
                pq[f"wd_embs_at_k{kk}"] = wd_embs_value
               
            pq[f"combined_at_k{kk}"] = pq["smv_at_k100"] + pq["wig_at_k100"]
            # print(f"WIG:{pq['wig_at_k100']}")
            # print(f"RBS:{pq['rbs_at_k100']}")
            per_query[qid] = pq
            # ------------------------------------------------------------

    # Averages across queries
    ndcg = {k: round(sum(v) / len(trec_scores), 5) for k, v in all_ndcgs.items()}
    _map = {k: round(sum(v) / len(trec_scores), 5) for k, v in all_aps.items()}
    recall = {k: round(sum(v) / len(trec_scores), 5) for k, v in all_rec.items()}
    prec = {k: round(sum(v) / len(trec_scores), 5) for k, v in all_prec.items()}

    # Per-query MRR lists, then average
    _mrr_lists = mrr(qrels, results, k_values)
    _mrr = {k: round(sum(v) / len(trec_scores), 5) for k, v in _mrr_lists.items()}

    if return_per_query:
        return ndcg, _map, recall, prec, _mrr, per_query
    else:
        return ndcg, _map, recall, prec, _mrr
