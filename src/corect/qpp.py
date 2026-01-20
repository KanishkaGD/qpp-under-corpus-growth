from typing import List, Set

import numpy as np
from scipy.stats import wasserstein_distance


EPS = 1e-9


def _scores_to_array(scores: np.ndarray) -> np.ndarray:
    """Convert scores to a 1D float array."""
    return np.asarray(scores, dtype=float).ravel()


def _window(arr: np.ndarray, start: int, end: int) -> np.ndarray:
    """Slice a window while clamping boundaries to valid indices."""
    start = max(0, start)
    end = max(start, min(arr.size, end))
    return arr[start:end]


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


def integral_evt_safety(scores: np.ndarray, k: int = 100, window: int = 9999, growth_factor: int = 100, **kwargs) -> float:
    """
    Predicts retention by measuring the average margin between top-k scores and an EVT-based noise ceiling.

    Args:
        scores: 1D array of retrieval scores.
        k: The number of top documents to evaluate.
        window: Number of tail documents to use for noise estimation.
        growth_factor: Multiplier used to project for corpus growth.
    """
    s = _scores_to_array(scores)
    if s.size < k + 10 or k <= 0:
        return np.nan

    tail = _window(s, k + 50, k + window)
    if tail.size < 10:
        return np.nan

    mu, sigma = np.mean(tail), np.std(tail) + EPS
    evt_shift = sigma * np.sqrt(2 * np.log(growth_factor))
    noise_ceiling = mu + evt_shift

    return float(np.mean(s[:k] - noise_ceiling))


def wig(scores: np.ndarray, k: int = 100, offset: int = 50, **kwargs) -> float:
    """
    Computes Weighted Information Gain (WIG) between top-k and baseline scores.

    Args:
        scores: 1D array of retrieval scores.
        k: Rank cutoff for top documents.
        offset: Rank depth after k to begin the baseline/corpus sample.
    """
    s = _scores_to_array(scores)
    if s.size < k + 2 or k <= 0:
        return np.nan

    mean_top_k = float(np.mean(s[:k]))
    start = min(s.size, k + offset)
    baseline_region = s[start:]

    if baseline_region.size == 0:
        return np.nan
    return float(mean_top_k - np.mean(baseline_region))


def nqc(scores: np.ndarray, k: int = 100, offset: int = 50, eps: float = 1e-9, ddof: int = 1, **kwargs) -> float:
    """
    Computes Normalized Query Commitment (NQC) based on top-k score dispersion.

    Args:
        scores: 1D array of retrieval scores.
        k: Rank cutoff for top documents.
        offset: Rank depth after k to begin the baseline/corpus sample.
        eps: Small constant for numerical stability.
        ddof: Delta degrees of freedom for standard deviation.
    """
    s = _scores_to_array(scores)
    if s.size < k + 10 or k <= 0:
        return np.nan

    dispersion = float(np.std(s[:k], ddof=ddof))
    start = min(s.size, k + offset)
    baseline_region = s[start:]

    corpus_score = (
        float(np.mean(baseline_region)) if baseline_region.size >= 10 else float(np.mean(s))
    )
    return float(dispersion / (abs(corpus_score) + eps))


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


def robust_integral_safety(scores: np.ndarray, k: int = 100, confusion_buffer: int = 500, noise_window: int = 2000, growth_factor: int = 100, **kwargs) -> float:
    """
    Calculates safety margins while excluding hard-negatives from the noise floor estimation.

    Args:
        scores: 1D array of retrieval scores.
        k: The number of top documents to evaluate.
        confusion_buffer: Number of documents to skip after k to avoid hard distractors.
        noise_window: Number of documents to sample for the background noise floor.
        growth_factor: Multiplier used to project for corpus growth.
    """
    s = _scores_to_array(scores)
    noise_start = k + confusion_buffer
    noise_end = min(s.size, noise_start + noise_window)

    if s.size < k + confusion_buffer + 10 or k <= 0 or (noise_end - noise_start) < 50:
        return np.nan

    noise_segment = s[noise_start:noise_end]
    mu, sigma = np.mean(noise_segment), np.std(noise_segment) + EPS

    evt_shift = sigma * np.sqrt(2 * np.log(growth_factor))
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
