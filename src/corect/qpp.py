# src/corect/qpp.py
import numpy as np
from scipy.stats import norm
from scipy.stats import genpareto
from scipy.special import gammaincc  # add at top
from typing import Optional
import math
from scipy.stats import ks_2samp
from scipy.stats import wasserstein_distance

def _softmax_from_scores(scores, zscore=True, eps=1e-9):
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0:
        return None
    if zscore:
        mu = s.mean()
        sd = s.std()
        s = (s - mu) / (sd + eps)
    logits = s - s.max()
    p = np.exp(logits)
    p /= p.sum() + eps
    return p

def score_entropy(scores, zscore=True, eps=1e-9):
    """
    Returns (H_norm in [0,1], ease = 1 - H_norm).
    """
    p = _softmax_from_scores(scores, zscore=zscore, eps=eps)
    if p is None:
        return None, None
    K = len(p)
    H = -(p * np.log(p + eps)).sum()
    H_norm = H / np.log(K)
    ease = 1.0 - H_norm
    return float(H_norm), float(ease)

def mass_top_m(scores, m=10, zscore=True, eps=1e-9):
    """
    Softmax mass contained in the top-m ranks.
    """
    p = _softmax_from_scores(scores, zscore=zscore, eps=eps)
    if p is None:
        return None
    m = min(int(m), len(p))
    return float(p[:m].sum())

def top1_prob(scores, zscore=True, eps=1e-9):
    p = _softmax_from_scores(scores, zscore=zscore, eps=eps)
    if p is None:
        return None
    return float(p[0])

def effective_rank(scores, zscore=True, eps=1e-9):
    """
    exp(H) (“effective number of participants”), and its fraction of K.
    """
    p = _softmax_from_scores(scores, zscore=zscore, eps=eps)
    if p is None:
        return None, None
    H = -(p * np.log(p + eps)).sum()
    eff = float(np.exp(H))
    return eff, float(eff / len(p))



def _tail(scores, start_rank=20):
    s = np.asarray(scores, float)
    return s[start_rank:] if s.size > start_rank else s[-max(1, s.size//3):]

def noise_max_gaussian(scores, M=10, tail_start=20, eps=1e-9):
    """Predict expected max of noise when corpus xM bigger, assuming tail ~ N(mu, sigma^2)."""
    t = _tail(scores, tail_start)
    if t.size < 5: return None
    mu, sd = float(np.mean(t)), float(np.std(t) + eps)
    # E[max of n iid Normal] ≈ mu + sd * Φ^{-1}( (n-0.375)/(n+0.25) )
    # we only model the *incremental* M-fold growth; scale by M
    n_eff = max(2, int(len(scores) * M))  # proxy
    p = (n_eff - 0.375) / (n_eff + 0.25)
    z = norm.ppf(np.clip(p, 1e-6, 1-1e-6))
    return mu + sd * z

def overtake_risk(scores, M=10, tail_start=20):
    """Approximate P(max_noise^M > s_top) under Normal tail."""
    t = _tail(scores, tail_start)
    if t.size < 5: return None
    mu, sd = float(np.mean(t)), float(np.std(t) + 1e-9)
    s_top = float(scores[0])
    # For Normal tail, single noise CDF at s_top:
    p_single = norm.cdf((s_top - mu) / sd)
    # Max of N≈len(scores)*M noise vars:
    N = max(1, int(len(scores) * M))
    return 1.0 - (p_single ** N)



# --- helpers ---
def _zscore_array(scores, eps=1e-9):
    s = np.asarray(scores, float)
    if s.size == 0:
        return None, 0.0, 1.0
    mu, sd = float(s.mean()), float(s.std())
    z = (s - mu) / (sd + eps)
    return z, mu, sd

def _tail_from_z(z, start_rank=20):
    z = np.asarray(z, float)
    if z.size <= start_rank:
        # fall back: last third if not enough for a tail segment
        return z[-max(1, z.size // 3):]
    return z[start_rank:]



# --- (1) normalized exceedance risk at cutoff k ---
def risk_exceed_k(scores, k=100, M=10, tail_start=100, eps=1e-9):
    """
    Per-query *z*-scored exceedance risk at rank-k:
    approximate probability that, after M× growth, at least one 'noise'
    item exceeds the current score threshold at rank k.
    Returned in [0,1], higher = greater displacement risk at k.
    """
    z, _, _ = _zscore_array(scores, eps)
    if z is None or z.size < max(5, k):
        return None

    t = _tail_from_z(z, tail_start)
    if t.size < 5:
        return None

    mu_t = float(np.mean(t))
    sd_t = float(np.std(t) + eps)

    k_use = min(k, len(z))
    t_k = float(z[k_use - 1])  # score at rank k in z units

    # Single-sample exceedance probability at t_k under tail Normal:
    # p_single = P(noise > t_k)
    p_single = 1.0 - float(norm.cdf((t_k - mu_t) / sd_t))
    p_single = max(0.0, min(1.0, p_single))

    # Number of *additional* candidates after growth (incremental):
    N_add = max(1, int(len(z) * max(M - 1, 0)))
    # Poisson approx for at-least-one exceedance:
    risk = 1.0 - np.exp(-N_add * p_single)
    return float(risk)

# --- (4) the gap feature at cutoff k ---
def gap_at_k(scores, k=100, M=10, tail_start=20, eps=1e-9):
    """
    Gap between current rank-k score (z units) and predicted noise max after M× growth.
    Larger gap ⇒ more headroom ⇒ more stable Recall@k.
    """
    z, _, _ = _zscore_array(scores, eps)
    if z is None or z.size < max(5, k):
        return None
    pred = noise_max_normal_z(scores, M=M, tail_start=tail_start, eps=eps)
    if pred is None:
        return None
    t_k = float(z[min(k, len(z)) - 1])
    return float(t_k - pred)

def expected_exceeders_k(
    scores,
    k: int = 100,
    M: float = 10,
    tail_start: int = 100,
    tail_len: int | None = None,
    min_tail: int = 20,
    zscore: bool = True,
    n_strategy: str = "len",    # {"len","tail"}  → N_base = K  or  (K - tail_start)
    use_additional: bool = True, # True: N = N_base*(M-1), False: N = N_base*M
    return_risk: bool = False,   # if True, return (E, 1-exp(-E))
    eps: float = 1e-9,
):
    """
    Expected number of *new* (additional) non-relevant items that will exceed the
    baseline rank-k score when the corpus grows ×M, using a Normal fit to the tail.

    - scores: descending score list
    - k: cutoff rank that defines the threshold t (we use t = scores[min(k-1, K-1)])
    - M: growth factor
    - tail_start: index where we start modeling the 'noise tail' (0-based)
    - min_tail: if tail_len < min_tail, fall back to last min_tail items
    - zscore: z-score the whole list before fitting the tail (recommended)
    - n_strategy:
        "len"  → N_base = K                  (more stable across queries; default)
        "tail" → N_base = max(1, K - tail_start)
    - use_additional: use only additional draws after growth (×(M-1)) vs total (×M)
    - return_risk: if True, also return Poisson at-least-one probability 1-exp(-E)

    Returns:
        E  (float ≥ 0)            or
        (E, risk) with risk = 1 - exp(-E)  if return_risk=True
        None only if K < 5 or tail too degenerate
    """
    s = np.asarray(scores, float)
    K = int(s.size)
    if K < 5:
        return None

    # Optional per-query normalization to compare across queries
    if zscore:
        mu_s = float(np.mean(s))
        sd_s = float(np.std(s) + eps)
        s = (s - mu_s) / sd_s

    # Threshold at rank k (safe if K < k)
    t = float(s[min(max(k, 1) - 1, K - 1)])

    # Tail segment
    ts = min(max(int(tail_start), 0), max(K - 1, 0))
    if tail_len is not None and tail_len > 0:
        te = min(K, ts + int(tail_len))
        tail = s[ts:te]
        # If too small, widen conservatively to ensure stability
        if tail.size < min_tail:
            # try to keep the window ending at `te` to stay near the cutoff
            lo = max(0, te - max(min_tail, tail_len))
            tail = s[lo:te]
    else:
        tail = s[ts:]
        if tail.size < min_tail:
            tail = s[-min_tail:]
    if tail.size < 3:
        return None

    mu = float(np.mean(tail))
    sd = float(np.std(tail))
    if not np.isfinite(sd) or sd < 1e-12:
        # near-constant tail
        return (0.0, 0.0) if return_risk else 0.0

    # Single-sample exceedance probability P(noise > t)
    z = (t - mu) / (sd + eps)
    p_exceed = float(1.0 - norm.cdf(z))
    p_exceed = float(np.clip(p_exceed, 0.0, 1.0))

    # Candidate count at size M
    if n_strategy == "tail":
        N_base = max(1, K - ts)
    else:  # "len" (default): more stable dynamic range
        N_base = max(1, K)
    N = int(round(N_base * ((M - 1) if use_additional else M)))
    if N <= 0 or p_exceed == 0.0:
        return (0.0, 0.0) if return_risk else 0.0

    # Expected # of new exceeders
    E = float(N * p_exceed)
    if not np.isfinite(E) or E < 0:
        E = 0.0

    if return_risk:
        risk = float(1.0 - np.exp(-E))  # Poisson “at least one”
        return E, risk
    return E

def k_gap_z(scores, k=100, tail_start=50, eps=1e-9):
    """
    Z-scored gap between s_k and s_{k+1}, normalized by tail sd.
    Larger => more separation => more stable (lower risk).
    """
    s = np.asarray(scores, float)
    K = s.size
    if K < k+1:  # need k+1 to define the gap
        return None
    t  = float(s[k-1])
    t1 = float(s[k])     # k+1 (0-based index k)
    # use tail to estimate local noise scale
    tail = s[tail_start:] if tail_start < K-1 else s[-max(10, K//5):]
    sd = float(np.std(tail) + eps)
    return float((t - t1) / sd)

def k_crowding(scores, k=100, eps_scale=0.5, tail_start=50, eps=1e-9):
    """
    'Crowding' around the cutoff: fraction of items within ±(eps_scale * tail_sd)
    of s_k. Higher => denser near cutoff => more fragile.
    Returns value in [0,1].
    """
    s = np.asarray(scores, float)
    K = s.size
    if K < k: 
        return None
    t = float(s[k-1])
    tail = s[tail_start:] if tail_start < K-1 else s[-max(10, K//5):]
    sd = float(np.std(tail) + eps)
    band = eps_scale * sd
    if band <= 0:
        return 0.0
    # count items whose score is within the band around t
    within = np.abs(s - t) <= band
    return float(np.mean(within))

def composite_risk_unsup(scores, k=100, M=10, tail_start=None, eps=1e-9):
    """
    Unsupervised risk score (higher => more likely ΔRecall@k drop), using only scores:
      risk ≈ E_k(M) * (1 + crowding_k) / (tau + z_gap_k)
    where:
      - E_k(M): expected_exceeders_k (Poisson mean) using tail near k
      - crowding_k: density near s_k (0..1)
      - z_gap_k: z-scored (s_k - s_{k+1}) (>=0); larger gap reduces risk
    All pieces are bounded for stability.
    """
    s = np.asarray(scores, float)
    K = s.size
    if K < max(5, k+1):
        return None

    # choose a tail that focuses on the cutoff region by default
    if tail_start is None:
        tail_start = min(max(50, k), max(1, K//2))

    # expected new impostors (already unsupervised)
    E = expected_exceeders_k(s, k=k, M=M, tail_start=tail_start, min_tail=20, use_additional=True)
    if E is None:
        return None

    # crowding and gap
    crowd = k_crowding(s, k=k, eps_scale=0.5, tail_start=tail_start)  # 0..1
    zgap  = k_gap_z(s, k=k, tail_start=tail_start)                    # >=0 roughly
    if crowd is None or zgap is None:
        return None

    # stabilize: cap extremes and avoid divide-by-zero
    E_cap     = min(E, 1e3)
    crowd_cap = min(max(crowd, 0.0), 1.0)
    zgap_cap  = max(zgap, 0.0)

    tau = 0.25  # small cushion so big gaps meaningfully reduce risk
    risk = (E_cap * (1.0 + crowd_cap)) / (tau + zgap_cap)
    # optional squashing to reduce outliers:
    return float(np.log1p(risk))



def expected_displacements_bottom_k_old(
    scores,
    k: int = 100,
    M: float = 10.0,
    L: int = 5,               # only the bottom-L of the top-k
    delta: int = 1,           # start of the modeling window below k: [k+delta, k+delta+window)
    window: int = 500,         # width of the local tail window
    n_base: str = "k",         # {"k","window","fixed"} for base draw count
    n_fixed: float | None = None,
    robust_scale: bool = True, # use MAD→σ for stability
    global_zscore: bool = False,
    eps: float = 1e-9,
):
    """
    Unsupervised expected number of displaced items among the *bottom-L of top-k*
    when the corpus grows ×M.

    Steps:
      1) Fit a Normal(μ,σ²) to a local window of scores just below the cutoff k:
         tail = scores[ k+delta : k+delta+window ] (with safe fallbacks).
      2) For each i in {k-L+1,...,k}, compute p_i = P(X > s_i) under that Normal.
      3) With N_add additional draws (≈ base*(M-1)), use Poisson approx:
         r_i = 1 - exp(-N_add * p_i);  expected displaced ≈ sum_i r_i.

    Returns:
      displaced (float), log1p_displaced (float)
      or (None, None) on insufficient data.
    """
    s = np.asarray(scores, float)
    K = int(s.size)
    if K < max(k + 1, 20):   # need at least ~k and some tail to fit
        return None, None

    k = min(k, K - 1)
    L = max(1, min(L, k))
    if global_zscore:
        s = (s - s.mean()) / (s.std() + eps)
    # --- local tail window just below k ---
    start = min(k + max(delta, 1), K - 1)
    end   = min(start + max(window, 10), K)
    tail = s[start:end]
    if tail.size < 10:
        # fallback: last `window` elements
        tail = s[max(K - window, 0): K]
    if tail.size < 10:
        return None, None

    # --- fit μ, σ on that local tail ---
    mu = float(np.mean(tail))
    if robust_scale:
        med = float(np.median(tail))
        mad = float(np.median(np.abs(tail - med))) + eps
        sigma = 1.4826 * mad
    else:
        sigma = float(np.std(tail) + eps)

    if not np.isfinite(sigma) or sigma <= 0:
        return 0.0, 0.0

    # --- bottom-L of top-k: indices [k-L, ..., k-1] in 0-based ---
    s_bottom = s[k - L: k]

    # per-slot exceedance probabilities under Normal(μ,σ²)
    z = (s_bottom - mu) / sigma
    p = 1.0 - norm.cdf(z)
    p = np.clip(p, 0.0, 1.0)

    # base count of draws for scaling N_add
    if n_base == "k":
        base = float(k)
    elif n_base == "window":
        base = float(tail.size)
    elif n_base == "fixed":
        base = float(n_fixed if n_fixed is not None else k)
    else:
        base = float(k)

    N_add = max(1.0, base * max(M - 1.0, 0.0))

    lam = N_add * p              # vector of Poisson means
    r   = 1.0 - np.exp(-lam)     # at-least-one exceedance per slot
    displaced = float(np.sum(r)) # expected displaced among bottom-L
    return displaced, float(np.log1p(displaced))


def expected_displacements_bottom_k(
    scores,
    k: int = 100,
    M: float = 10.0,
    L: int = 5,                 # only the bottom-L of the top-k
    delta: int = 1,             # start of the modeling window below k: [k+delta, k+delta+window)
    window: int = 500,          # width of the local tail window
    n_base: str = "k",          # {"k","window","fixed"} for base draw count
    n_fixed: float | None = None,
    robust_scale: bool = False,  # use MAD→σ for stability
    global_zscore: bool = False,
    eps: float = 1e-9,
):
    """
    Unsupervised expected number of displaced items among the *bottom-L of top-k* when the corpus grows ×M.

    Double-counting fix: for the j-th weakest slot we add P[Poisson(N_add * p_j) >= j] and sum j=1..L.
    This avoids counting one strong exceedance multiple times across nested thresholds.
    """
    s = np.asarray(scores, float)
    K = int(s.size)
    if K < max(k + 1, 20):  # need at least ~k and some tail to fit
        return None, None

    k = min(k, K - 1)
    L = max(1, min(L, k))

    if global_zscore:
        s = (s - s.mean()) / (s.std() + eps)

    # --- local tail window just below k ---
    start = min(k + max(delta, 1), K - 1)
    end = min(start + max(window, 10), K)
    tail = s[start:end]
    if tail.size < 10:  # fallback: last window elements
        tail = s[max(K - window, 0): K]
    if tail.size < 10:
        return None, None
    
    # --- fit μ, σ on that local tail ---
    mu = float(np.mean(tail))
    if robust_scale:
        med = float(np.median(tail))
        mad = float(np.median(np.abs(tail - med))) + eps
        sigma = 1.4826 * mad
    else:
        sigma = float(np.std(tail) + eps)
    if not np.isfinite(sigma) or sigma <= 0:
        return 0.0, 0.0

    # --- bottom-L of top-k: indices [k-L, ..., k-1] in 0-based ---
    s_bottom = s[k - L: k]

    # per-slot exceedance probabilities under Normal(μ,σ²)
    z = (s_bottom - mu) / sigma
    p = 1.0 - norm.cdf(z)
    p = np.clip(p, 0.0, 1.0)

    # base count of draws for scaling N_add
    if n_base == "k":
        base = float(k)
    elif n_base == "window":
        base = float(tail.size)
    elif n_base == "fixed":
        base = float(n_fixed if n_fixed is not None else k)
    else:
        base = float(k)

    N_add = max(1.0, base * max(M - 1.0, 0.0))

    # --- double-counting-safe aggregation ---
    # thresholds weakest→strongest within bottom-L
    p_ordered = p[::-1]
    lam = N_add * p_ordered

    # j = 1..L; Poisson survival P[X >= j] = gammaincc(j, lam)
    j_idx = np.arange(1, L + 1, dtype=float)
    sf = gammaincc(j_idx, lam)  # broadcasts elementwise
    displaced = float(np.sum(sf))
    score = displaced/L
    return displaced, float(np.log1p(displaced))


def mean_gap_around_k(scores, k: int = 100, w: int = 20, eps: float = 1e-9):
    """
    Unitless, robust gap around k:
      zΔ = (μ_in - μ_out) / (1.4826 * MAD(local) + eps)
    where local = the 2w items around k (as available).
    """
    s = np.asarray(scores, float)
    n = s.size
    if not (1 <= k <= n - 1):
        raise ValueError(f"'k' must be between 1 and {n-1}, got {k}")

    in_start, in_end = max(0, k - w), k
    out_start, out_end = k, min(n, k + w)
    inside = s[in_start:in_end]
    outside = s[out_start:out_end]
    if inside.size == 0 or outside.size == 0:
        raise ValueError("Insufficient items to form inside/outside windows.")

    mu_in = float(inside.mean())
    mu_out = float(outside.mean())
    delta = mu_in - mu_out

    local = np.concatenate([inside, outside])
    med = float(np.median(local))
    mad = float(np.median(np.abs(local - med)))
    scale = 1.4826 * mad + eps
    # Fallback if ties crush MAD:
    if scale <= 2 * eps:
        scale = float(np.std(local, ddof=1) + eps)

    return float(delta / scale)


def _robust_sigma_from_iqr(x: np.ndarray, eps: float = 1e-12) -> float:
    """Robust scale: IQR -> sigma (Normal equiv)."""
    x = np.asarray(x, float)
    q75, q25 = np.percentile(x, [75.0, 25.0])
    iqr = max(q75 - q25, 0.0)
    # 0.7413 ≈ 1 / 1.349 converts IQR to sigma for normal data
    return max(0.7413 * iqr, eps)

def edge_softness_risk(
    scores,
    k: int = 100,
    M: float = 10.0,
    L: int = 30,         # how many from inside top-k to include (bottom-L of top-k)
    W: int = 200,        # how many right below k to include
    alpha: float = 3.0,  # steepness of logistic mapping
    beta: float = 0.0,   # center shift of logistic (z - beta)
    eps: float = 1e-12,
):
    """
    Edge-Softness Risk (ESR): purely local, robust, no tail extrapolation.
      - Take inside window A = scores[k-L : k] (bottom-L of top-k)
      - Take outside window B = scores[k : k+W] (just below k)
      - Robust margin:   margin = median(A) - median(B)
      - Robust noise:    sigma  = RobustSigma(IQR) of A∪B
      - Softness z:      z = margin / sigma
      - Base risk:       base = 1 / (1 + exp(alpha * (z - beta)))   in (0,1)
      - M scaling:       mfac = log(M) / log(1000) clipped to [0,1]
                         risk = 1 - (1 - base) ** mfac              in [0,1]

    Intuition: small margin relative to local noise ⇒ soft/flat edge ⇒ higher risk.
    Monotone in M: larger growth → larger risk for the same softness.
    """
    s = np.asarray(scores, float)
    N0 = int(s.size)
    if N0 <= k:
        raise ValueError("Not enough scores for the requested k.")
    # window bounds
    L = int(max(1, min(L, k)))
    W = int(max(10, min(W, N0 - k)))
    # windows
    A = s[k - L : k]           # inside (bottom-L of top-k)
    B = s[k : k + W]           # just below k
    if A.size == 0 or B.size == 0:
        raise ValueError("Empty local windows; adjust L/W.")

    # robust margin & noise
    med_in  = float(np.median(A))
    med_out = float(np.median(B))
    margin  = med_in - med_out
    sigma   = _robust_sigma_from_iqr(np.concatenate([A, B]), eps=eps)
    z       = margin / max(sigma, eps)

    # logistic mapping (soft edge -> high base)
    base = 1.0 / (1.0 + np.exp(alpha * (z - beta)))

    # scale with growth M (so M=1 -> 0; M=1000 -> ≈ base)
    mfac = 0.0 if M <= 1.0 else min(1.0, np.log(M) / np.log(1000.0))
    risk = 1.0 - (1.0 - base) ** mfac

    # a couple of handy diagnostics
    gap_k   = float(s[k-1] - s[k]) if k < N0 and k-1 >= 0 else float("nan")
    return {
        "risk": float(risk),
        "base": float(base),
        "softness_z": float(z),
        "margin": float(margin),
        "sigma_robust": float(sigma),
        "gap_k": gap_k,
        "k": k, "L": L, "W": W, "M": float(M),
        "N0": N0,
        "med_in": med_in, "med_out": med_out,
    }

def margin_at_k(scores, k=100, L=30, W=200):
    s = np.asarray(scores, float)
    N0 = int(s.size)
    if N0 <= k:
        raise ValueError("Not enough scores for the requested k.")
    # window bounds
    L = int(max(1, min(L, k)))
    W = int(max(10, min(W, N0 - k)))
    # windows
    A = s[k - L : k]           # inside (bottom-L of top-k)
    B = s[k : k + W]           # just below k
    if A.size == 0 or B.size == 0:
        raise ValueError("Empty local windows; adjust L/W.")

    # robust margin & noise
    med_in  = float(np.median(A))
    med_out = float(np.median(B))
    margin  = med_in - med_out
    return margin

def iqr_margin_at_k(scores, k=100, L=30, W=200):
    s = np.asarray(scores, float); N = s.size
    L = max(1, min(L, k)); W = max(10, min(W, N-k))
    A = s[k-L:k]; B = s[k:k+W]
    if A.size==0 or B.size==0: return np.nan
    Aq1 = np.percentile(A, 25.0); Bq3 = np.percentile(B, 75.0)
    return float(Aq1 - Bq3)

def spacing_hmean_at_k(scores, k=100, R=5, eps=1e-12):
    s = np.asarray(scores, float); N = s.size
    if not (R >= 1 and k+R <= N and k-R >= 0): return np.nan
    gaps=[]
    for r in range(R):
        i_in  = k-1-r
        i_out = k+r
        gaps.append(max(s[i_in] - s[i_out], 0.0))
    gaps = np.array(gaps, float)
    return float(R / np.sum(1.0/np.maximum(gaps, eps)))


def _robust_sigma_iqr(x, eps=1e-12):
    q75, q25 = np.percentile(x, [75, 25])
    iqr = max(q75 - q25, 0.0)
    return max(0.7413 * iqr, eps)  # IQR->sigma

def soft_dominance_at_k(scores, k=100, L=30, W=200, eps=1e-12):
    s = np.asarray(scores, float)
    N = s.size
    L = max(1, min(L, k)); W = max(10, min(W, N-k))
    A = s[k-L:k]      # inside
    B = s[k:k+W]      # outside
    if A.size == 0 or B.size == 0: return np.nan
    sigma = robust_sigma_iqr(np.concatenate([A, B]), eps=eps)
    sd = np.sqrt(2.0) * sigma
    # pairwise deltas; vectorized via broadcasting
    d = A[:, None] - B[None, :]
    p_stay = norm.cdf(d / sd)          # P(A remains > B after jitter)
    return float(np.mean(p_stay))


def combine_margin_spacing_AND(scores, k=100, L=50, W=200, R=5, alpha=3.0):
    s = np.asarray(scores, float)
    A = s[k-L:k]; B = s[k:k+W]
    if A.size==0 or B.size==0: return {"safety": np.nan, "risk": np.nan}

    # components (larger = safer)
    margin = float(np.median(A) - np.median(B))
    # spacing HM
    gaps = [max(s[k-1-r] - s[k+r], 0.0) for r in range(R)
            if 0 <= k-1-r and k+r < s.size]
    if not gaps: return {"safety": np.nan, "risk": np.nan}
    spacing_hm = float(R / np.sum(1.0 / np.maximum(gaps, 1e-12)))

    # shared robust scale to make them comparable
    sigma = _robust_sigma_iqr(np.concatenate([A, B]))

    # scale-free safety (larger = safer)
    m_z = margin / sigma
    sp_z = spacing_hm / sigma
    safety_z = min(m_z, sp_z)

    # map to risk in [0,1] (larger = worse), no labels needed
    risk = 1.0 / (1.0 + np.exp(alpha * safety_z))  # soft AND; smaller safety -> bigger risk

    return {"safety": float(safety_z), "risk": float(risk),
            "margin": float(margin), "spacing_hm": float(spacing_hm), "sigma": float(sigma)}


def slope_out_at_k(scores, k=100, W=200):
    s = np.asarray(scores, float); N = s.size
    W = max(10, min(W, N-k))
    y = s[k:k+W]
    if y.size < 10: return np.nan
    x = np.arange(y.size, dtype=float)
    b, a = np.polyfit(x, y, 1)   # y ≈ a + b x
    return float(-b) 

def relevant_at_risk(qrels_ids, ranked_doc_ids, k=100, L=30):
    # qrels_ids: set of relevant docids for this query
    # ranked_doc_ids: list of docids sorted by score desc
    band = ranked_doc_ids[k-L:k]
    return sum(1 for d in band if d in qrels_ids)  # or / L

def ks_greater_at_k(scores, k=100, L=30, W=200):
    s = np.asarray(scores, float); N = s.size
    L = max(1, min(L, k)); W = max(10, min(W, N-k))
    A = s[k-L:k]; B = s[k:k+W]
    if A.size == 0 or B.size == 0: return np.nan
    stat, _ = ks_2samp(A, B, alternative='less')  # A tends to be larger than B
    return float(stat)  # larger = safer

def w1_at_k(scores, k=100, L=30, W=500):
    s = np.asarray(scores, float); N = s.size
    L = max(1, min(L, k)); W = max(10, min(W, N-k))
    A = s[k-L:k]; B = s[k:k+W]
    if A.size == 0 or B.size == 0: return np.nan
    return float(wasserstein_distance(A, B))