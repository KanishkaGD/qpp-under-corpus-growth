from __future__ import annotations

from typing import List

import numpy as np
from scipy.stats import wasserstein_distance

EPS = 1e-9


def _scores_to_array(scores: np.ndarray) -> np.ndarray:
    return np.asarray(scores, dtype=float).ravel()


def _window(arr: np.ndarray, start: int, end: int) -> np.ndarray:
    start = max(0, start)
    end = max(start, min(arr.size, end))
    return arr[start:end]


def _embeddings_to_2d(embeddings: np.ndarray) -> np.ndarray:
    emb = np.asarray(embeddings, dtype=float)
    if emb.ndim != 2:
        raise ValueError(f"`doc_embeddings` must be 2D [n_docs, dim], got shape={emb.shape}.")
    if emb.shape[0] < 2:
        raise ValueError("`doc_embeddings` must contain at least 2 documents.")
    if emb.shape[1] < 1:
        raise ValueError("`doc_embeddings` must have embedding dimension >= 1.")
    return emb


def _query_to_1d(query_embedding: np.ndarray, dim: int) -> np.ndarray:
    q = np.asarray(query_embedding, dtype=float).ravel()
    if q.size != dim:
        raise ValueError(f"`query_embedding` length ({q.size}) must match doc dim ({dim}).")
    return q


def _resolve_top_tail_indices(n_docs: int, k: int, w: int) -> tuple[int, int]:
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
    emb = _embeddings_to_2d(doc_embeddings)
    mode = str(sim).lower()
    if mode == "cosine":
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.maximum(norms, float(eps))
        return emb @ emb.T
    if mode in {"dot", "inner_product"}:
        return emb @ emb.T
    raise ValueError(f"Unsupported similarity `{sim}`. Use one of: cosine, dot, inner_product.")


def _mean_pairwise_similarity_from_vectors(
    vectors: np.ndarray,
    *,
    include_diag: bool,
) -> float:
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


def w1_at_k(scores: np.ndarray, k: int = 100, L: int = 30, W: int = 500) -> float:
    """
    Wasserstein-1 distance between scores immediately above and below the cutoff.

    Notes:
        `scores` is expected to be sorted in descending rank order (best-first).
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


def wig(scores: np.ndarray, k: int = 100, offset: int = 0, **kwargs) -> float:
    """
    Weighted Information Gain (WIG): mean(top-k) - mean(background).

    Notes:
        `scores` is expected to be sorted in descending rank order (best-first).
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
    Normalized Query Commitment (NQC): std(top-k) / |mean(background)|.

    Notes:
        `scores` is expected to be sorted in descending rank order (best-first).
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

    Notes:
        `scores` is expected to be sorted in descending rank order (best-first).
    """
    s = _scores_to_array(scores)
    if k <= 0 or s.size < k:
        return np.nan
    k = int(k)
    ddof = int(ddof)
    if ddof >= k:
        ddof = 0
    top = s[:k]
    return float(np.mean(top) * np.std(top, ddof=ddof))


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
    Robust Standard Deviation (RSD): bootstrap estimate of std(top-k).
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
    pairRatio (adjusted window): mean(top[1..k]) / mean(tail[k+1..k+w]).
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
    mu_tail = _mean_pairwise_similarity_from_vectors(
        emb_use[k_eff : k_eff + w_eff], include_diag=include_diag
    )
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
    A-pairRatio (adjusted window): pairRatio over A_ij = S_ij * s(q,d_i) * s(q,d_j).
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
        d_use = emb_n
    elif mode in {"dot", "inner_product"}:
        q = _query_to_1d(query_embedding, emb_k.shape[1])
        qd = emb_k @ q
        d_use = emb_k
    else:
        return np.nan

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
    return pair_ratio(doc_embeddings, **kwargs)


def A_pairRatio(query_embedding: np.ndarray, doc_embeddings: np.ndarray, **kwargs) -> float:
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
    Original (paper-window) pairRatio with two cutoffs.

    Compute:
      mu_top    = mean(W[1..tau_i, 1..tau_i])
      mu_bottom = mean(W[tau_j..k,  tau_j..k])

    Return:
      (mu_top / (mu_bottom + eps)) - 1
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
    Original (paper-window) A-pairRatio with two cutoffs.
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


def wand_embs(
    doc_embeddings: np.ndarray,
    *,
    sim: str = "cosine",
    include_diag: bool = False,
    eps: float = EPS,
    **kwargs,
) -> float:
    """
    WAND-embs: weighted average neighbour degree on a thresholded similarity graph.
    """
    try:
        emb = _embeddings_to_2d(doc_embeddings)
    except ValueError:
        return np.nan

    W = _pairwise_similarity_matrix(emb, sim=sim, eps=eps)
    if not include_diag:
        np.fill_diagonal(W, 0.0)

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

    vals: List[float] = []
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
    WD-embs: density of a thresholded similarity graph.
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
    e = int(np.sum(np.triu(A, k=1)))
    return float((2.0 * float(e)) / float(n * (n - 1)))
