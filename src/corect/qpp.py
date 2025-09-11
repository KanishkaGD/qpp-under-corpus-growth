# src/corect/qpp.py
import numpy as np

def score_entropy(scores, zscore=True, eps=1e-9):
    """
    scores: list/np.array of top-K retrieval scores (descending).
    Returns (H_norm, ease) where H_norm in [0,1], ease = 1 - H_norm.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0:
        return None, None
    if zscore:
        mu = s.mean()
        sd = s.std()
        s = (s - mu) / (sd + eps)
    # softmax over per-query normalized scores
    logits = s - s.max()                # numeric stability
    p = np.exp(logits)
    p /= p.sum() + eps
    H = -(p * np.log(p + eps)).sum()
    H_norm = H / np.log(len(p))
    ease = 1.0 - H_norm
    return float(H_norm), float(ease)
