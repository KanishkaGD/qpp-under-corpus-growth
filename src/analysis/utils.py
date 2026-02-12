import pytrec_eval
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Optional, Dict
import numpy as np

from analysis.qpp import (
    w1_at_k,
    nqc,
    wig,
    smv,
    rsd,
)
# ----------------- knobs (defaults) -----------------
RISK_KS: List[int] = [100]

# Per-feature windows
MARGIN_L, MARGIN_W = 100, 9999
FULL_TOPK_CAP = 9995

# Robust Std Dev (bootstrap) knobs
RSD_TRIALS = 200
RSD_SEED = 0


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

            # -------- Risk / shape features (around k = RISK_KS) --------
            # Full sorted scores (optionally capped for sanity)
            full_sorted = sorted(
                results[qid].items(), key=lambda kv: kv[1], reverse=True
            )
            scores_full = np.array(
                [score for _, score in full_sorted[:FULL_TOPK_CAP]], dtype=float
            )

            for kk in RISK_KS:
                ws_stat = w1_at_k(scores_full, k=kk, L=MARGIN_L, W=MARGIN_W)

                nqc_value = nqc(
                    scores_full,
                    k=kk,
                )

                wig_value = wig(
                    scores_full,
                    k=kk,
                )

                smv_value = smv(
                    scores_full,
                    k=kk,
                )

                rsd_value = rsd(
                    scores_full,
                    k=kk,
                    trials=RSD_TRIALS,
                    seed=RSD_SEED,
                )
                
                # Store

                pq[f"ws_at_k{kk}"] = ws_stat
                pq[f"nqc_at_k{kk}"] = nqc_value
                pq[f"wig_at_k{kk}"] = wig_value
                pq[f"smv_at_k{kk}"] = smv_value
                pq[f"rsd_at_k{kk}"] = -rsd_value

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
