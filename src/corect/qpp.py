from typing import List, Set
import math

import numpy as np
from scipy.stats import wasserstein_distance, kendalltau


EPS = 1e-9


def _scores_to_array(scores: np.ndarray) -> np.ndarray:
    """Convert scores to a 1D float array."""
    return np.asarray(scores, dtype=float).ravel()


def _window(arr: np.ndarray, start: int, end: int) -> np.ndarray:
    """Slice a window while clamping boundaries to valid indices."""
    start = max(0, start)
    end = max(start, min(arr.size, end))
    return arr[start:end]


def _embeddings_to_2d(embeddings: np.ndarray) -> np.ndarray:
    """Convert embeddings to a 2D float array of shape [n_docs, dim]."""
    emb = np.asarray(embeddings, dtype=float)
    if emb.ndim != 2:
        raise ValueError(f"`doc_embeddings` must be 2D [n_docs, dim], got shape={emb.shape}.")
    if emb.shape[0] < 2:
        raise ValueError("`doc_embeddings` must contain at least 2 documents.")
    if emb.shape[1] < 1:
        raise ValueError("`doc_embeddings` must have embedding dimension >= 1.")
    return emb


def _query_to_1d(query_embedding: np.ndarray, dim: int) -> np.ndarray:
    """Convert query embedding to 1D float array of length `dim`."""
    q = np.asarray(query_embedding, dtype=float).ravel()
    if q.size != dim:
        raise ValueError(f"`query_embedding` length ({q.size}) must match doc dim ({dim}).")
    return q


def _resolve_top_tail_indices(n_docs: int, k: int, w: int) -> tuple[int, int]:
    """
    Resolve and validate (k, w) for:
      top block: ranks 1..k
      tail block: ranks (k+1)..(k+w)

    Returns:
      k_eff: effective top cutoff in [2, n_docs-1]
      w_eff: effective tail width in [1, n_docs-k_eff]
    """
    k = int(k)
    w = int(w)
    if k <= 1:
        raise ValueError("`k` must be > 1.")
    if w <= 0:
        raise ValueError("`w` must be > 0.")
    if n_docs < (k + 1):
        raise ValueError("Need at least k+1 documents to form a tail block after k.")
    k_eff = min(k, n_docs - 1)
    w_eff = min(w, n_docs - k_eff)
    if w_eff <= 0:
        raise ValueError("Tail width becomes empty after clipping.")
    return k_eff, w_eff


def _pairwise_similarity_matrix(
    doc_embeddings: np.ndarray,
    *,
    sim: str = "cosine",
    eps: float = EPS,
) -> np.ndarray:
    """
    Build pairwise similarity matrix S for doc embeddings.

    sim:
      - "cosine": L2-normalize rows and use dot-product.
      - "dot"/"inner_product": raw dot-product.
    """
    emb = _embeddings_to_2d(doc_embeddings)
    mode = str(sim).lower()
    if mode == "cosine":
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.maximum(norms, float(eps))
        return emb @ emb.T
    if mode in {"dot", "inner_product"}:
        return emb @ emb.T
    raise ValueError(f"Unsupported similarity `{sim}`. Use one of: cosine, dot, inner_product.")


def _submatrix_mean(mat: np.ndarray, start: int, end: int, include_diag: bool) -> float:
    """Mean similarity over a square submatrix mat[start:end, start:end]."""
    block = mat[start:end, start:end]
    if block.size == 0:
        return np.nan
    if include_diag:
        return float(np.mean(block))

    if block.shape[0] < 2:
        return np.nan
    mask = ~np.eye(block.shape[0], dtype=bool)
    vals = block[mask]
    if vals.size == 0:
        return np.nan
    return float(np.mean(vals))


def _mean_pairwise_similarity_from_vectors(
    vectors: np.ndarray,
    *,
    include_diag: bool,
) -> float:
    """
    Mean of all pairwise dot-products within `vectors`.

    This returns the mean over a full n x n Gram block (or off-diagonal if include_diag=False)
    without explicitly constructing the Gram matrix:

      sum_{i,j} v_i·v_j = ||sum_i v_i||^2
      sum_i v_i·v_i = sum_i ||v_i||^2
    """
    v = _embeddings_to_2d(vectors)
    n = v.shape[0]
    if include_diag:
        s = np.sum(v, axis=0, dtype=np.float64)
        total = float(s @ s)
        return float(total / float(n * n))

    if n < 2:
        return np.nan

    s = np.sum(v, axis=0, dtype=np.float64)
    total = float(s @ s)
    diag = float(np.sum(v * v))
    return float((total - diag) / float(n * (n - 1)))


def _mean_pairwise_adjusted_similarity(
    doc_vectors: np.ndarray,
    qd: np.ndarray,
    *,
    include_diag: bool,
) -> float:
    """
    Mean of adjusted similarities A_ij = (d_i·d_j) * qd_i * qd_j within a block.

    Let z_i = qd_i * d_i. Then:
      sum_{i,j} A_ij = ||sum_i z_i||^2
      sum_i A_ii = sum_i ||d_i||^2 * qd_i^2
    """
    d = _embeddings_to_2d(doc_vectors)
    qd = np.asarray(qd, dtype=float).ravel()
    if qd.size != d.shape[0]:
        return np.nan

    n = d.shape[0]
    z = d * qd[:, None]
    s = np.sum(z, axis=0, dtype=np.float64)
    total = float(s @ s)
    if include_diag:
        return float(total / float(n * n))

    if n < 2:
        return np.nan
    diag = float(np.sum(np.sum(d * d, axis=1) * (qd * qd)))
    return float((total - diag) / float(n * (n - 1)))


def pair_ratio(
    doc_embeddings: np.ndarray,
    *,
    k: int = 100,
    w: int = 500,
    sim: str = "cosine",
    include_diag: bool = False,
    eps: float = EPS,
    **kwargs,
) -> float:
    """
    Coherence contrast metric from Vlachou & Macdonald (2024).

    Computes:
      pairRatio = mean(S[1:k, 1:k]) / mean(S[k+1:k+w, k+1:k+w])

    where S is the document-document similarity matrix over top-k retrieved docs.

    Args:
        doc_embeddings: Array [n_docs, dim] of retrieved document embeddings in rank order.
        k: Cutoff depth for the top block (ranks 1..k).
        w: Tail window size after k (ranks k+1..k+w).
        sim: Similarity function for S ("cosine", "dot", "inner_product").
        include_diag: Whether to include diagonal terms in block means.
        eps: Numerical stabilizer for denominator.
    """
    try:
        emb = _embeddings_to_2d(doc_embeddings)
        k_eff, w_eff = _resolve_top_tail_indices(emb.shape[0], k=k, w=w)
    except ValueError:
        return np.nan

    emb_use = emb[: k_eff + w_eff]
    mode = str(sim).lower()
    if mode == "cosine":
        norms = np.linalg.norm(emb_use, axis=1, keepdims=True)
        emb_use = emb_use / np.maximum(norms, float(eps))
    elif mode not in {"dot", "inner_product"}:
        return np.nan

    mu_top = _mean_pairwise_similarity_from_vectors(emb_use[:k_eff], include_diag=include_diag)
    mu_tail = _mean_pairwise_similarity_from_vectors(emb_use[k_eff : k_eff + w_eff], include_diag=include_diag)

    if np.isnan(mu_top) or np.isnan(mu_tail):
        return np.nan
    return float(mu_top / (mu_tail + float(eps)))


def a_pair_ratio(
    query_embedding: np.ndarray,
    doc_embeddings: np.ndarray,
    *,
    k: int = 100,
    w: int = 500,
    sim: str = "cosine",
    include_diag: bool = False,
    eps: float = EPS,
    **kwargs,
) -> float:
    """
    Query-anchored adjusted pairRatio from Vlachou & Macdonald (2024).

    Builds adjusted matrix:
      A_ij = S_ij * s(q, d_i) * s(q, d_j)

    then applies the same top/tail ratio as `pair_ratio`.
    """
    try:
        emb = _embeddings_to_2d(doc_embeddings)
        k_eff, w_eff = _resolve_top_tail_indices(emb.shape[0], k=k, w=w)
    except ValueError:
        return np.nan

    emb_k = emb[: k_eff + w_eff]
    mode = str(sim).lower()
    if mode == "cosine":
        norms = np.linalg.norm(emb_k, axis=1, keepdims=True)
        emb_n = emb_k / np.maximum(norms, float(eps))
        q = _query_to_1d(query_embedding, emb_n.shape[1])
        q = q / max(float(np.linalg.norm(q)), float(eps))
        qd = emb_n @ q
    elif mode in {"dot", "inner_product"}:
        q = _query_to_1d(query_embedding, emb_k.shape[1])
        qd = emb_k @ q
    else:
        return np.nan

    if mode == "cosine":
        d_use = emb_n
    else:
        d_use = emb_k

    mu_top = _mean_pairwise_adjusted_similarity(d_use[:k_eff], qd[:k_eff], include_diag=include_diag)
    mu_tail = _mean_pairwise_adjusted_similarity(
        d_use[k_eff : k_eff + w_eff],
        qd[k_eff : k_eff + w_eff],
        include_diag=include_diag,
    )
    if np.isnan(mu_top) or np.isnan(mu_tail):
        return np.nan
    return float(mu_top / (mu_tail + float(eps)))


def pairRatio(doc_embeddings: np.ndarray, **kwargs) -> float:
    """Alias for `pair_ratio` to match paper naming."""
    return pair_ratio(doc_embeddings, **kwargs)


def A_pairRatio(query_embedding: np.ndarray, doc_embeddings: np.ndarray, **kwargs) -> float:
    """Alias for `a_pair_ratio` to match paper naming."""
    return a_pair_ratio(query_embedding, doc_embeddings, **kwargs)


def pair_ratio_original(
    doc_embeddings: np.ndarray,
    *,
    tau_i: int,
    tau_j: int,
    k: int,
    sim: str = "cosine",
    include_diag: bool = False,
    eps: float = EPS,
    **kwargs,
) -> float:
    """
    Original (paper-style) pairRatio windowing with two cutoffs.

    Let ranks be 1-indexed. Given hyperparameters:
      - tau_i: end of "top" block
      - tau_j: start of "bottom" block
      - k: evaluation depth (end of bottom block)

    Compute:
      mu_top    = mean(W[1..tau_i, 1..tau_i])
      mu_bottom = mean(W[tau_j..k,  tau_j..k])

    and return:
      pairRatio_original = (mu_top / (mu_bottom + eps)) - 1

    Notes:
      - This differs from `pair_ratio`, which uses a contiguous tail window (k+1..k+w).
      - By default, diagonal entries are excluded from the mean (include_diag=False).
    """
    try:
        emb = _embeddings_to_2d(doc_embeddings)
    except ValueError:
        return np.nan

    tau_i = int(tau_i)
    tau_j = int(tau_j)
    k = int(k)
    if tau_i <= 0 or tau_j <= 0 or k <= 0:
        return np.nan
    if not (tau_i < tau_j <= k):
        return np.nan
    if emb.shape[0] < k:
        return np.nan

    emb_k = emb[:k]
    mode = str(sim).lower()
    if mode == "cosine":
        norms = np.linalg.norm(emb_k, axis=1, keepdims=True)
        emb_k = emb_k / np.maximum(norms, float(eps))
    elif mode not in {"dot", "inner_product"}:
        return np.nan

    # Convert 1-indexed rank cutoffs to 0-indexed slices.
    top_vectors = emb_k[:tau_i]
    bottom_vectors = emb_k[tau_j - 1 : k]

    mu_top = _mean_pairwise_similarity_from_vectors(top_vectors, include_diag=include_diag)
    mu_bottom = _mean_pairwise_similarity_from_vectors(bottom_vectors, include_diag=include_diag)
    if np.isnan(mu_top) or np.isnan(mu_bottom):
        return np.nan
    return float(mu_top / (mu_bottom + float(eps)) - 1.0)


def a_pair_ratio_original(
    query_embedding: np.ndarray,
    doc_embeddings: np.ndarray,
    *,
    tau_i: int,
    tau_j: int,
    k: int,
    sim: str = "cosine",
    include_diag: bool = False,
    eps: float = EPS,
    **kwargs,
) -> float:
    """
    Original (paper-style) query-anchored adjusted pairRatio (A-pairRatio) windowing.

    Builds an adjusted matrix:
      A_ij = W_ij * s(q, d_i) * s(q, d_j)

    then computes the same two-cutoff contrast as `pair_ratio_original`:
      mu_top    = mean(A[1..tau_i, 1..tau_i])
      mu_bottom = mean(A[tau_j..k,  tau_j..k])

    and returns:
      a_pairRatio_original = (mu_top / (mu_bottom + eps)) - 1
    """
    try:
        emb = _embeddings_to_2d(doc_embeddings)
    except ValueError:
        return np.nan

    tau_i = int(tau_i)
    tau_j = int(tau_j)
    k = int(k)
    if tau_i <= 0 or tau_j <= 0 or k <= 0:
        return np.nan
    if not (tau_i < tau_j <= k):
        return np.nan
    if emb.shape[0] < k:
        return np.nan

    emb_k = emb[:k]
    mode = str(sim).lower()
    if mode == "cosine":
        norms = np.linalg.norm(emb_k, axis=1, keepdims=True)
        emb_n = emb_k / np.maximum(norms, float(eps))
        q = _query_to_1d(query_embedding, emb_n.shape[1])
        q = q / max(float(np.linalg.norm(q)), float(eps))
        qd = emb_n @ q
        d_use = emb_n
    elif mode in {"dot", "inner_product"}:
        q = _query_to_1d(query_embedding, emb_k.shape[1])
        qd = emb_k @ q
        d_use = emb_k
    else:
        return np.nan

    start = tau_j - 1
    mu_top = _mean_pairwise_adjusted_similarity(d_use[:tau_i], qd[:tau_i], include_diag=include_diag)
    mu_bottom = _mean_pairwise_adjusted_similarity(d_use[start:k], qd[start:k], include_diag=include_diag)
    if np.isnan(mu_top) or np.isnan(mu_bottom):
        return np.nan
    return float(mu_top / (mu_bottom + float(eps)) - 1.0)


def ac_embs(
    scores: np.ndarray,
    doc_embeddings: np.ndarray,
    *,
    sim: str = "cosine",
    include_diag: bool = False,
    row_normalize: bool = True,
    eps: float = EPS,
    **kwargs,
) -> float:
    """
    Embedding spatial autocorrelation (AC-embs).

    Given:
      - scores s_i = Score(d_i) for the top-k retrieved docs (in rank order),
      - embedding similarity matrix W over the same docs,

    compute diffused scores:
      s_tilde = W * s

    and return Pearson correlation corr(s_tilde, s).

    Notes:
      - If row_normalize=True, W is normalized to be row-stochastic before diffusion.
      - If include_diag=False, diagonal entries are set to 0 before normalization/diffusion.
    """
    s = _scores_to_array(scores)
    try:
        emb = _embeddings_to_2d(doc_embeddings)
    except ValueError:
        return np.nan
    if emb.shape[0] != s.size:
        return np.nan
    if s.size < 2:
        return np.nan

    W = _pairwise_similarity_matrix(emb, sim=sim, eps=eps)
    if not include_diag:
        np.fill_diagonal(W, 0.0)

    if row_normalize:
        row_sums = np.sum(W, axis=1, keepdims=True, dtype=np.float64)
        W = W / np.maximum(row_sums, float(eps))

    s_tilde = W @ s

    s_mean = float(np.mean(s))
    t_mean = float(np.mean(s_tilde))
    s_cent = s - s_mean
    t_cent = s_tilde - t_mean
    denom = float(np.sqrt(np.sum(s_cent * s_cent) * np.sum(t_cent * t_cent)))
    if denom <= 0.0:
        return np.nan
    return float(np.sum(s_cent * t_cent) / denom)


def wand_embs(
    doc_embeddings: np.ndarray,
    *,
    sim: str = "cosine",
    include_diag: bool = False,
    eps: float = EPS,
    **kwargs,
) -> float:
    """
    Weighted Average Neighbour Degree over embedding similarities (WAND-embs).

    Treat the similarity matrix W as a graph adjacency, prune edges by thresholding:
      edge(i,j) exists if W_ij > mean(W)

    Then compute average neighbour degree:
      AND = (1/|V|) * sum_i mean_{j in N(i)} deg(j)

    Returns NaN if the pruned graph has no edges.
    """
    try:
        emb = _embeddings_to_2d(doc_embeddings)
    except ValueError:
        return np.nan

    W = _pairwise_similarity_matrix(emb, sim=sim, eps=eps)
    if not include_diag:
        np.fill_diagonal(W, 0.0)

    # Threshold at (off-diagonal) mean similarity.
    if include_diag:
        thr = float(np.mean(W))
    else:
        n = W.shape[0]
        if n < 2:
            return np.nan
        thr = float(np.sum(W) / float(n * (n - 1)))

    A = (W > thr).astype(np.int32)
    np.fill_diagonal(A, 0)

    deg = np.sum(A, axis=1).astype(np.int32)
    if int(np.sum(deg)) == 0:
        return np.nan

    vals = []
    for i in range(A.shape[0]):
        if deg[i] <= 0:
            continue
        neigh = np.flatnonzero(A[i])
        if neigh.size == 0:
            continue
        vals.append(float(np.mean(deg[neigh])))
    if not vals:
        return np.nan
    return float(np.mean(vals))


def wd_embs(
    doc_embeddings: np.ndarray,
    *,
    sim: str = "cosine",
    include_diag: bool = False,
    eps: float = EPS,
    **kwargs,
) -> float:
    """
    Weighted Density over embedding similarities (WD-embs).

    Using the same pruned graph as WAND-embs (W_ij > mean(W)), compute density:
      density = 2|E| / (|V|(|V|-1))

    Returns NaN if |V| < 2.
    """
    try:
        emb = _embeddings_to_2d(doc_embeddings)
    except ValueError:
        return np.nan

    n = emb.shape[0]
    if n < 2:
        return np.nan

    W = _pairwise_similarity_matrix(emb, sim=sim, eps=eps)
    if not include_diag:
        np.fill_diagonal(W, 0.0)

    if include_diag:
        thr = float(np.mean(W))
    else:
        thr = float(np.sum(W) / float(n * (n - 1)))

    A = (W > thr).astype(np.int32)
    np.fill_diagonal(A, 0)
    # Undirected edge count (assumes symmetric W).
    e = int(np.sum(np.triu(A, k=1)))
    return float((2.0 * float(e)) / float(n * (n - 1)))


def relevant_at_risk(qrels_ids: Set[str], ranked_doc_ids: List[str], k: int = 100, L: int = 30) -> int:
    """
    Counts relevant documents in the sensitivity band near the rank cutoff.

    Args:
        qrels_ids: Set of ground-truth relevant document IDs.
        ranked_doc_ids: Ordered list of retrieved document IDs.
        k: The rank cutoff point.
        L: The window size preceding k to inspect.
    """
    if k <= 0 or L <= 0:
        return 0

    start = max(0, k - L)
    end = min(len(ranked_doc_ids), k)
    band = ranked_doc_ids[start:end]
    return sum(1 for doc_id in band if doc_id in qrels_ids)


def w1_at_k(scores: np.ndarray, k: int = 100, L: int = 30, W: int = 500) -> float:
    """
    Computes Wasserstein-1 distance between scores above and below the cutoff.

    Args:
        scores: 1D array of retrieval scores (sorted descending).
        k: The rank cutoff point.
        L: Window size for the top distribution (scores[k-L:k]).
        W: Window size for the bottom distribution (scores[k:k+W]).
    """
    s = _scores_to_array(scores)
    n = s.size
    if k <= 0 or k >= n:
        return np.nan

    L = int(max(1, min(L, k)))
    W = int(max(10, min(W, max(0, n - k))))

    top_window = _window(s, k - L, k)
    bottom_window = _window(s, k, k + W)

    if top_window.size == 0 or bottom_window.size == 0:
        return np.nan
    return float(wasserstein_distance(top_window, bottom_window))


def integral_evt_safety(
    scores: np.ndarray,
    k: int = 100,
    window: int = 9999,
    growth_factor: int = 100,
    confusion_buffer: int = 50,
    **kwargs,
) -> float:
    """
    Predicts retention by measuring the average margin between top-k scores and an EVT-based noise ceiling.

    Args:
        scores: 1D array of retrieval scores.
        k: The number of top documents to evaluate.
        window: Number of tail documents to use for noise estimation (after `confusion_buffer`).
        growth_factor: Multiplier used to project for corpus growth.
        confusion_buffer: Number of documents to skip after k before estimating the noise floor.
    """
    s = _scores_to_array(scores)
    k = int(k)
    window = int(window)
    confusion_buffer = int(confusion_buffer)
    if k <= 0 or window <= 0 or confusion_buffer < 0 or s.size < k:
        return np.nan

    gf = float(growth_factor)
    if not np.isfinite(gf) or gf <= 0:
        return np.nan
    gf = max(1.0, gf)

    noise_start = k + confusion_buffer
    tail = _window(s, noise_start, noise_start + window)
    if tail.size < 10:
        return np.nan

    mu, sigma = np.mean(tail), np.std(tail) + EPS
    evt_shift = sigma * np.sqrt(2 * np.log(gf))
    noise_ceiling = mu + evt_shift

    return float(np.mean(s[:k] - noise_ceiling))


def wig(scores: np.ndarray, k: int = 100, offset: int = 0, **kwargs) -> float:
    """
    Computes Weighted Information Gain (WIG): difference between mean top-k score and
    a background mean score sampled from a baseline region below rank k.

    Args:
        scores: 1D array of retrieval scores.
        k: Rank cutoff for top documents.
        offset: Number of ranks to skip after k before sampling the baseline region.
    """
    s = _scores_to_array(scores)
    if k <= 0 or s.size < k:
        return np.nan

    offset = int(offset)
    if offset < 0:
        return np.nan

    mean_top_k = float(np.mean(s[:k]))
    baseline = _window(s, int(k) + offset, int(k) + offset + int(k))
    if baseline.size == 0:
        return np.nan
    background_mean = float(np.mean(baseline))
    return float(mean_top_k - background_mean)


def nqc(scores: np.ndarray, k: int = 100, offset: int = 50, eps: float = 1e-9, ddof: int = 1, **kwargs) -> float:
    """
    Computes Normalized Query Commitment (NQC) as dispersion(top-k) normalized by
    a background mean score sampled from a baseline region below rank k.

    Args:
        scores: 1D array of retrieval scores.
        k: Rank cutoff for top documents.
        offset: Number of ranks to skip after k before sampling the baseline region.
        eps: Small constant for numerical stability.
        ddof: Delta degrees of freedom for standard deviation.
    """
    s = _scores_to_array(scores)
    if k <= 0 or s.size < k:
        return np.nan

    k = int(k)
    offset = int(offset)
    if offset < 0:
        return np.nan

    ddof = int(ddof)
    if ddof >= k:
        ddof = 0

    dispersion = float(np.std(s[:k], ddof=ddof))
    baseline = _window(s, k + offset, k + offset + k)
    if baseline.size == 0:
        return np.nan
    background_mean = float(np.mean(baseline))
    return float(dispersion / (abs(background_mean) + eps))


def smv(scores: np.ndarray, k: int = 100, ddof: int = 1, **kwargs) -> float:
    """
    Score Magnitude and Variance (SMV): mean(top-k) * std(top-k).

    Args:
        scores: 1D array of retrieval scores.
        k: Rank cutoff for top documents.
        ddof: Delta degrees of freedom for standard deviation.
    """
    s = _scores_to_array(scores)
    if k <= 0 or s.size < k:
        return np.nan

    top = s[:k]
    return float(np.mean(top) * np.std(top, ddof=ddof))


def rbs(
    scores: np.ndarray,
    *,
    k: int = 100,
    p: float = 0.8,
    assume_sorted_desc: bool = True,
    **kwargs,
) -> float:
    """
    Rank-Biased Score (RBS): exponentially-decayed weighted average of scores.

    RBS = (1 - p) * Σ_{i=1..k} s_i * p^{i-1}

    Args:
        scores: 1D array of retrieval scores.
        k: Rank cutoff for the weighted average.
        p: Persistence parameter in [0, 1). Higher values emphasize deeper ranks.
        assume_sorted_desc: Whether `scores` is already sorted descending.
    """
    s = _scores_to_array(scores)
    if not assume_sorted_desc:
        s = np.sort(s)[::-1]

    n = s.size
    k = int(k)
    if k <= 0 or n < k:
        return np.nan

    p = float(p)
    if not np.isfinite(p) or p < 0.0 or p >= 1.0:
        return np.nan
    if k == 1 or p == 0.0:
        return float(s[0])

    weights = (1.0 - p) * np.power(p, np.arange(k, dtype=np.float64))
    return float(np.sum(s[:k] * weights))


def rbs_skew(
    scores: np.ndarray,
    *,
    k: int = 100,
    p: float = 0.8,
    eps: float = 1e-9,
    assume_sorted_desc: bool = True,
    **kwargs,
) -> float:
    """
    Simple skew proxy using RBS vs. the mean of top-k scores.

    Returns a normalized difference:
        (RBS - mean(top-k)) / (abs(mean(top-k)) + eps)
    """
    s = _scores_to_array(scores)
    if not assume_sorted_desc:
        s = np.sort(s)[::-1]

    k = int(k)
    if k <= 0 or s.size < k:
        return np.nan

    mu = float(np.mean(s[:k]))
    rbs_val = rbs(s, k=k, p=p, assume_sorted_desc=True)
    if np.isnan(rbs_val) or np.isnan(mu):
        return np.nan
    return float((rbs_val - mu) / (abs(mu) + float(eps)))


def robustness_kendall_tau(
    scores: np.ndarray,
    *,
    k: int = 100,
    trials: int = 50,
    sigma: float | None = 0.01,
    sigma_frac: float | None = None,
    seed: int | None = 0,
    assume_sorted_desc: bool = True,
    **kwargs,
) -> float:
    """
    Ranking robustness term ξ(q) via score perturbation and Kendall's τ.

    Approach (scores-only):
      - Treat items as fixed indices (0..n-1).
      - Compare the original order of the top-k items with their order induced by
        re-ranking after adding Gaussian noise to scores.

    Args:
        scores: 1D array of retrieval scores.
        k: Depth of "incumbent" items whose relative order we track.
        trials: Number of perturbation trials to average over.
        sigma: Std-dev of Gaussian noise to add to scores (ignored if sigma_frac is set).
        sigma_frac: If set, uses sigma = sigma_frac * std(scores).
        seed: RNG seed for reproducibility (None for random).
        assume_sorted_desc: Whether `scores` is already sorted descending.
    """
    s = _scores_to_array(scores)
    if not assume_sorted_desc:
        s = np.sort(s)[::-1]

    n = s.size
    k = int(k)
    trials = int(trials)
    if k <= 0 or n < k or trials <= 0:
        return np.nan
    if k == 1:
        return 1.0

    if sigma_frac is not None:
        sigma_val = float(sigma_frac) * float(np.std(s) + EPS)
    else:
        sigma_val = float(sigma) if sigma is not None else 0.0
    if sigma_val < 0:
        return np.nan
    if sigma_val == 0.0:
        return 1.0

    rng = np.random.default_rng(seed)
    incumbents = np.arange(k, dtype=np.int64)
    original_order = np.arange(k, dtype=np.int64)

    taus = np.empty(trials, dtype=np.float64)
    for t in range(trials):
        perturbed = s + rng.normal(0.0, sigma_val, size=n)
        perm = np.argsort(-perturbed)  # descending
        inv_rank = np.empty(n, dtype=np.int64)
        inv_rank[perm] = np.arange(n, dtype=np.int64)
        perturbed_ranks_for_incumbents = inv_rank[incumbents]

        tau = kendalltau(original_order, perturbed_ranks_for_incumbents).correlation
        taus[t] = 0.0 if (tau is None or np.isnan(tau)) else float(tau)

    return float(np.mean(taus))


def uef(
    base_predictor,
    scores: np.ndarray,
    *,
    k: int = 100,
    stability_k: int | None = None,
    trials: int = 50,
    sigma: float | None = 0.01,
    sigma_frac: float | None = None,
    seed: int | None = 0,
    assume_sorted_desc: bool = True,
    **kwargs,
) -> float:
    """
    Utility Estimation Framework wrapper:
      UEF_φ(q) = φ(q) * ξ(q)

    Where φ is a base QPP predictor (e.g., wig/nqc/smv) and ξ is a ranking-robustness
    factor computed via score perturbation and Kendall's τ.
    """
    s = _scores_to_array(scores)
    if not assume_sorted_desc:
        s = np.sort(s)[::-1]

    phi = float(base_predictor(s, k=k, **kwargs))
    if np.isnan(phi):
        return np.nan

    k_stab = int(stability_k) if stability_k is not None else int(k)
    xi = robustness_kendall_tau(
        s,
        k=k_stab,
        trials=trials,
        sigma=sigma,
        sigma_frac=sigma_frac,
        seed=seed,
        assume_sorted_desc=True,
    )
    if np.isnan(xi):
        return np.nan
    return float(phi * xi)


def uef_wig(scores: np.ndarray, **kwargs) -> float:
    """Convenience: `uef(wig, scores, ...)`."""
    return uef(wig, scores, **kwargs)


def uef_nqc(scores: np.ndarray, **kwargs) -> float:
    """Convenience: `uef(nqc, scores, ...)`."""
    return uef(nqc, scores, **kwargs)


def uef_smv(scores: np.ndarray, **kwargs) -> float:
    """Convenience: `uef(smv, scores, ...)`."""
    return uef(smv, scores, **kwargs)


def sigma_k(
    scores: np.ndarray,
    k: int = 100,
    ddof: int = 1,
    assume_sorted_desc: bool = True,
    **kwargs,
) -> float:
    """
    σ_k: standard deviation of the retrieval scores for the top-k retrieved documents.

    Args:
        scores: 1D array of retrieval scores.
        k: Rank cutoff for top documents.
        ddof: Delta degrees of freedom for standard deviation.
        assume_sorted_desc: Whether `scores` is already sorted descending.
    """
    s = _scores_to_array(scores)
    if not assume_sorted_desc:
        s = np.sort(s)[::-1]

    n = s.size
    if k <= 0 or n < k:
        return np.nan

    k = int(k)
    ddof = int(ddof)
    if k <= ddof:
        ddof = 0

    return float(np.std(s[:k], ddof=ddof))


def robust_integral_safety(
    scores: np.ndarray,
    k: int = 100,
    confusion_buffer: int = 500,
    noise_window: int = 2000,
    window: int | None = None,
    growth_factor: int = 100,
    **kwargs,
) -> float:
    """
    Calculates safety margins while excluding hard-negatives from the noise floor estimation.

    Args:
        scores: 1D array of retrieval scores.
        k: The number of top documents to evaluate.
        confusion_buffer: Number of documents to skip after k to avoid hard distractors.
        noise_window: Number of documents to sample for the background noise floor.
        window: Backwards-compatible alias for `noise_window`.
        growth_factor: Multiplier used to project for corpus growth.
    """
    if window is not None:
        noise_window = int(window)
    gf = float(growth_factor)
    if not np.isfinite(gf) or gf <= 0:
        return np.nan
    gf = max(1.0, gf)
    s = _scores_to_array(scores)
    noise_start = k + confusion_buffer
    noise_end = min(s.size, noise_start + noise_window)

    if s.size < k + confusion_buffer + 10 or k <= 0 or (noise_end - noise_start) < 50:
        return np.nan

    noise_segment = s[noise_start:noise_end]
    mu, sigma = np.mean(noise_segment), np.std(noise_segment) + EPS

    evt_shift = sigma * np.sqrt(2 * np.log(gf))
    return float(np.mean(s[:k] - (mu + evt_shift)))


def growth_noise_dropout(
    scores: np.ndarray,
    k: int = 100,
    W: int = 2000,
    offset: int = 0,
    sigma: float = 0.01,
    trials: int = 500,
    seed: int | None = 0,
    assume_sorted_desc: bool = True,
    return_details: bool = False,
    **kwargs,
) -> float | dict:
    """
    Noise-as-growth (local challengers) vulnerability proxy.

    Keeps the current top-k (incumbents) fixed, perturbs a near-head window of
    challenger scores, and estimates the expected dropout rate of incumbents.
    """
    s = _scores_to_array(scores)
    if not assume_sorted_desc:
        s = np.sort(s)[::-1]

    n = s.size
    if k <= 0 or n <= k or trials <= 0 or sigma < 0:
        out = np.nan
        return {"dropout_mean": out} if return_details else out

    start = k + int(offset)
    if start >= n:
        out = np.nan
        return {"dropout_mean": out} if return_details else out

    W = int(max(1, min(W, n - start)))
    challengers = s[start : start + W]
    if challengers.size == 0:
        out = np.nan
        return {"dropout_mean": out} if return_details else out

    rng = np.random.default_rng(seed)
    survive_allow = (k - 1) - np.arange(k, dtype=np.int32)
    head = s[:k]

    dropout = np.empty(int(trials), dtype=np.float64)
    for t in range(int(trials)):
        c = challengers + rng.normal(0.0, float(sigma), size=challengers.size)
        c.sort()  # ascending
        intruders = c.size - np.searchsorted(c, head, side="right")
        dropout[t] = 1.0 - float(np.mean(intruders <= survive_allow))

    dropout_mean = float(np.mean(dropout))
    if not return_details:
        return dropout_mean

    return {
        "dropout_mean": dropout_mean,
        "retention_mean": float(1.0 - dropout_mean),
        "dropout_std": float(np.std(dropout, ddof=1)) if dropout.size > 1 else 0.0,
    }


def rsd(
    scores: np.ndarray,
    k: int = 100,
    trials: int = 200,
    seed: int | None = 0,
    assume_sorted_desc: bool = True,
    ddof: int = 1,
    **kwargs,
) -> float:
    """
    Robust Standard Deviation (RSD): bootstrap estimate of std-dev of top-k scores.

    Args:
        scores: 1D array of retrieval scores.
        k: Rank cutoff for top documents.
        trials: Number of bootstrap resamples.
        seed: RNG seed for reproducibility (None for random).
        assume_sorted_desc: Whether `scores` is already sorted descending.
        ddof: Delta degrees of freedom for standard deviation.
    """
    s = _scores_to_array(scores)
    if not assume_sorted_desc:
        s = np.sort(s)[::-1]

    k = int(k)
    trials = int(trials)
    ddof = int(ddof)
    if k <= 1 or trials <= 0 or s.size < k:
        return np.nan

    top = s[:k]
    if ddof >= k:
        ddof = 0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(trials, k))
    samples = top[idx]
    stds = np.std(samples, axis=1, ddof=ddof)
    return float(np.mean(stds))


def recall_mass_depth(
    qrels_ids: Set[str],
    ranked_doc_ids: List[str],
    *,
    k_ref: int = 100,
    frac: float = 0.5,
    normalize: bool = True,
) -> float:
    """
    Smallest cutoff k (1-based) needed to reach a fraction of the *retrieved relevant mass* at k_ref.

    Definition (using recall):
      k_frac = min { k : Recall@k >= frac * Recall@k_ref }

    This is equivalent to using counts:
      Let r_ref = #relevant retrieved in top k_ref.
      Find the smallest k where #relevant retrieved in top k >= ceil(frac * r_ref).

    If `normalize=True`, returns k / k_ref_eff (in (0, 1]).
    Returns np.nan when r_ref == 0 or inputs are degenerate.
    """
    if k_ref <= 0 or not (0.0 < frac <= 1.0):
        return np.nan
    if not ranked_doc_ids:
        return np.nan

    rel = set(qrels_ids)
    k_ref_eff = min(int(k_ref), len(ranked_doc_ids))
    if k_ref_eff <= 0:
        return np.nan

    r_ref = sum(1 for doc_id in ranked_doc_ids[:k_ref_eff] if doc_id in rel)
    if r_ref <= 0:
        return np.nan

    target = int(math.ceil(frac * r_ref))
    if target <= 0:
        return np.nan

    cum = 0
    for i, doc_id in enumerate(ranked_doc_ids[:k_ref_eff], start=1):
        if doc_id in rel:
            cum += 1
            if cum >= target:
                return float(i) / float(k_ref_eff) if normalize else float(i)
    return 1.0 if normalize else float(k_ref_eff)


def half_recall_depth(
    qrels_ids: Set[str],
    ranked_doc_ids: List[str],
    *,
    k_ref: int = 100,
) -> float:
    """Convenience wrapper for `recall_mass_depth(..., frac=0.5)`."""
    return recall_mass_depth(qrels_ids, ranked_doc_ids, k_ref=k_ref, frac=0.5, normalize=True)


def k80_recall_depth(
    qrels_ids: Set[str],
    ranked_doc_ids: List[str],
    *,
    k_ref: int = 100,
) -> float:
    """Convenience wrapper for `recall_mass_depth(..., frac=0.8)`."""
    return recall_mass_depth(qrels_ids, ranked_doc_ids, k_ref=k_ref, frac=0.8, normalize=True)


def avg_relevant_rank(
    qrels_ids: Set[str],
    ranked_doc_ids: List[str],
    *,
    k: int = 100,
    normalize: bool = True,
) -> float:
    """
    Average rank of relevant documents among the top-k results.

    Args:
        qrels_ids: Set of ground-truth relevant document IDs.
        ranked_doc_ids: Ordered list of retrieved document IDs.
        k: Rank cutoff (top-k).
        normalize: If True, returns mean_rank / k_eff (in (0, 1]); else returns mean_rank (1-based).

    Returns:
        np.nan if there are no relevant docs retrieved in the top-k, or inputs are degenerate.
    """
    if k <= 0 or not ranked_doc_ids:
        return np.nan

    rel = set(qrels_ids)
    k_eff = min(int(k), len(ranked_doc_ids))
    if k_eff <= 0:
        return np.nan

    ranks: List[int] = []
    for i, doc_id in enumerate(ranked_doc_ids[:k_eff], start=1):
        if doc_id in rel:
            ranks.append(i)

    if not ranks:
        return np.nan

    mean_rank = float(np.mean(ranks))
    return (mean_rank / float(k_eff)) if normalize else mean_rank
