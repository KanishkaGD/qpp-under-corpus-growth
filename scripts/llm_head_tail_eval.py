# src/corect/scripts/llm_head_tail_eval.py
"""
LLM-based head/tail labeling using the same query loading approach as evaluation.

What it does
------------
1) Loads queries from HuggingFace: "anonymousaccount/CoRE" (queries + qrels).
   - Matches the evaluation path in src/corect/dataset_utils._load_core_data().
   - Filters to qids that appear in the chosen sub-corpus qrels ("passage" or "document").

2) Reads a baseline split file (metric-based head/tail), e.g.:
   resources/head_tail/JinaV3Wrapper/passage/split.json

3) Calls your LLM endpoint (OpenAI-compatible) for EACH query text:
   - base_url: https://llms-inference.innkube.fim.uni-passau.de
   - model: set via env or variable
   - Returns STRICT labels: "EASY" (top-20% easiest), "HARD" (top-20% hardest), or "MIDDLE" (otherwise).
   - Caches results to avoid re-calling the same qid multiple times.

4) Compares LLM labels to baseline head/tail:
   - Confusion/accuracy ignore "MIDDLE" (only evaluate where LLM said EASY/HARD).
   - Saves:
       a) JSON split **exactly** like the baseline format (only EASY→head_qids, HARD→tail_qids).
       b) CSV of per-qid labels on the overlap with baseline (shows EASY/HARD/MIDDLE).
       c) Cache file alongside the baseline.

Run
---
- Configure values in Config below or via env:
    LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
- Then:  python src/corect/scripts/llm_head_tail_eval.py
"""

import os
import re
import json
import time
import csv
from dataclasses import dataclass
from typing import Dict, Tuple, List, Set

# ---- Third-party deps (already in pyproject) ----
from datasets import load_dataset

# OpenAI-compatible client
try:
    from openai import OpenAI
except ImportError:
    # fallback for older `openai` package import style
    import openai
    OpenAI = None


# =========================
# ======= CONFIG ==========
# =========================

@dataclass
class Config:
    # Baseline (metric-based) split to compare against
    BASELINE_SPLIT_PATH: str = "resources/head_tail/JinaV3Wrapper/passage/split.json"

    # "passage" or "document"
    SUB_CORPUS: str = "passage"

    # HF dataset repo (as used in evaluation)
    HF_REPO: str = "anonymousaccount/CoRE"

    # LLM endpoint (OpenAI-compatible)
    LLM_BASE_URL: str = os.environ.get(
        "LLM_BASE_URL", "https://llms-inference.innkube.fim.uni-passau.de"
    )
    LLM_API_KEY: str = os.environ.get("LLM_API_KEY", "sk-4tvhnzTpmdO1DX9n79wA2w")
    LLM_MODEL: str = os.environ.get("LLM_MODEL", "qwen2.5")

    # Optional small sleep between calls to be nice to the server
    SLEEP_BETWEEN_CALLS: float = 0.0

    # Where to store outputs (co-located with baseline dir)
    # Will auto-derive from BASELINE_SPLIT_PATH.
    OUTPUT_DIR: str = None

    # Cache file for qid->LLM label (to avoid re-querying)
    CACHE_PATH: str = None

    # Temperature / max tokens for classification calls
    TEMPERATURE: float = 0.0
    MAX_TOKENS: int = 32  # allow JSON with reason


CFG = Config()
# Derive output & cache paths next to the baseline split
_baseline_dir = os.path.dirname(CFG.BASELINE_SPLIT_PATH)
if CFG.OUTPUT_DIR is None:
    CFG.OUTPUT_DIR = _baseline_dir
if CFG.CACHE_PATH is None:
    CFG.CACHE_PATH = os.path.join(_baseline_dir, "llm_label_cache.json")


# =========================
# === DATA LOADING (HF) ===
# =========================

def load_queries_from_hf(sub_corpus: str, hf_repo: str) -> Dict[str, str]:
    """
    Mirrors evaluation's _load_core_data() behavior:
    - load queries: load_dataset(hf_repo, "queries")["test"]
    - load qrels:   load_dataset(hf_repo, "qrels")[sub_corpus]
    - filter queries to those that appear in qrels keys
    Returns: dict {qid: text}
    """
    dataset_queries = load_dataset(hf_repo, "queries")["test"]
    dataset_qrels = load_dataset(hf_repo, "qrels")[sub_corpus]

    qrels = {}
    for q in dataset_qrels:
        qid = q["query-id"]
        qrels.setdefault(qid, {})
        qrels[qid][q["corpus-id"]] = q["type"]

    qids_in_qrels: Set[str] = set(qrels.keys())
    out = {}
    for row in dataset_queries:
        qid = row["_id"]
        if qid in qids_in_qrels:
            out[qid] = row["text"]
    return out


# =========================
# ====== LLM CALLING ======
# =========================

JSON_LABEL_RE = re.compile(r'"label"\s*:\s*"(EASY|HARD|MIDDLE)"', re.IGNORECASE)
FALLBACK_LABEL_RE = re.compile(r'\b(EASY|HARD|MIDDLE)\b', re.IGNORECASE)

SYSTEM_PROMPT = (
    "You are a strict 3-class classifier for web search query difficulty for dense retrieval "
    "on a large, general English web corpus (MS MARCO v2–like).\n"
    "Decide if the query belongs to:\n"
    "  - TOP-20% easiest queries  → label EXACTLY: EASY\n"
    "  - TOP-20% hardest queries  → label EXACTLY: HARD\n"
    "  - Otherwise                → label EXACTLY: MIDDLE\n\n"
    "Return STRICT JSON: {\"label\": \"EASY\"|\"HARD\"|\"MIDDLE\", \"reason\": \"...\"}.\n"
    "The 'label' MUST be one of EASY, HARD, MIDDLE. Keep 'reason' to ≤ 1 short sentence."
)

USER_TEMPLATE = """Classify this query by TOP-20% criterion.

Rules:
- EASY  (bottom 20% easiest): specific and well-specified; distinctive terms and qualifiers (entities, dates, places).
- HARD  (top 20% hardest): short/generic head terms; ambiguous/polysemous (e.g., "mercury", "jaguar") without qualifiers;
  multi-hop/comparative ("compare X vs Y" without context), vague ("best", "how to fix" with no details),
  time-sensitive without timeframe, missing location/constraints, or likely to surface many near-miss distractors.
- MIDDLE: everything else.

Calibration:
- Aim for ~20% EASY and ~20% HARD across a random batch.
- When torn between EASY and HARD: if the query lacks specificity or has ambiguity, choose HARD.
- When torn between EASY/HARD and MIDDLE: choose MIDDLE only if it clearly isn’t in the extreme 20% buckets.

Query:
{query}

Output ONLY strict JSON on one line:
{{"label": "EASY"|"HARD"|"MIDDLE", "reason": "..."}}"""

def make_client(base_url: str, api_key: str):
    if not api_key:
        raise RuntimeError("LLM_API_KEY is empty. Set env var LLM_API_KEY or fill Config.")
    if OpenAI is not None:
        return OpenAI(api_key=api_key, base_url=base_url)
    # Back-compat: older openai API
    openai.base_url = base_url
    openai.api_key = api_key
    return openai


def _extract_label_from_text(text: str) -> str:
    # Try JSON parse first
    try:
        obj = json.loads(text)
        lab = str(obj.get("label", "")).upper()
        if lab in ("EASY", "HARD", "MIDDLE"):
            return lab
    except Exception:
        pass
    # Try regex for JSON-ish
    m = JSON_LABEL_RE.search(text)
    if m:
        return m.group(1).upper()
    # Fallback: first standalone token
    m2 = FALLBACK_LABEL_RE.search(text)
    if m2:
        return m2.group(1).upper()
    return "MIDDLE"


def classify_query(client, model: str, query_text: str, temperature: float, max_tokens: int) -> str:
    """Return 'EASY', 'HARD', or 'MIDDLE'."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(query=query_text)},
    ]
    try:
        if OpenAI is not None:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = resp.choices[0].message.content.strip()
        else:
            # older openai API
            resp = client.ChatCompletion.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = resp["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"[WARN] LLM call failed: {e}; defaulting to MIDDLE")
        return "MIDDLE"

    return _extract_label_from_text(content)


# =========================
# ===== COMPARISON + IO ===
# =========================

def load_baseline_split(path: str) -> Tuple[Dict, Set[str], Set[str]]:
    with open(path, "r") as f:
        data = json.load(f)
    head_ids = set(data.get("head_qids", []))
    tail_ids = set(data.get("tail_qids", []))
    return data, head_ids, tail_ids


def load_cache(cache_path: str) -> Dict[str, str]:
    if os.path.isfile(cache_path):
        try:
            with open(cache_path, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_cache(cache_path: str, cache: Dict[str, str]) -> None:
    tmp = cache_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cache, f, indent=2, sort_keys=True)
    os.replace(tmp, cache_path)


def confusion_and_metrics(
    baseline_head: Set[str],
    baseline_tail: Set[str],
    llm_labels: Dict[str, str],
) -> Dict[str, float]:
    """
    Compute agreement only on queries where the LLM produced EASY/HARD (ignore MIDDLE).
    """
    usable = {q for q, lab in llm_labels.items() if lab in ("EASY", "HARD")}
    qids = sorted((baseline_head | baseline_tail) & usable)
    if not qids:
        return {}

    def base_label(q):
        return "HEAD" if q in baseline_head else "TAIL"

    TP = FP = TN = FN = 0
    for q in qids:
        b = base_label(q)
        l = "HEAD" if llm_labels[q] == "EASY" else "TAIL"
        if b == "HEAD" and l == "HEAD":
            TP += 1
        elif b == "HEAD" and l == "TAIL":
            FN += 1
        elif b == "TAIL" and l == "HEAD":
            FP += 1
        else:
            TN += 1

    total = TP + TN + FP + FN
    acc = (TP + TN) / total if total else 0.0
    prec_head = TP / (TP + FP) if (TP + FP) else 0.0
    rec_head = TP / (TP + FN) if (TP + FN) else 0.0
    f1_head = (2 * prec_head * rec_head) / (prec_head + rec_head) if (prec_head + rec_head) else 0.0
    # Jaccard on head sets (again only on usable qids)
    llm_head_set = {q for q in qids if llm_labels[q] == "EASY"}
    inter = len(llm_head_set & baseline_head)
    union = len((llm_head_set | baseline_head) & set(qids)) or 1
    jacc_head = inter / union

    return {
        "n": total,
        "tp": TP, "tn": TN, "fp": FP, "fn": FN,
        "accuracy": round(acc, 4),
        "precision_head": round(prec_head, 4),
        "recall_head": round(rec_head, 4),
        "f1_head": round(f1_head, 4),
        "jaccard_head_sets": round(jacc_head, 4),
        "llm_head_count": len(llm_head_set),
        "baseline_head_count": len(baseline_head & set(qids)),
    }


def save_llm_split(
    out_dir: str,
    baseline_blob: Dict,
    sub_corpus: str,           # kept for compatibility; unused here
    llm_model: str,
    llm_labels: Dict[str, str],
    queries: Dict[str, str],
    metrics: Dict[str, float], # kept for compatibility; unused here
) -> Tuple[str, str]:
    """
    Write the LLM split JSON in the SAME minimal format as the baseline file:
    {
      "baseline": { "dataset_size": ..., "dim": ..., "q": ..., "metric": ... },
      "head_qids": [...],   # ONLY queries labeled EASY (top-20%)
      "tail_qids": [...]    # ONLY queries labeled HARD (top-20% hardest)
    }
    (MIDDLE is not included.)

    Also writes a CSV comparison on overlapping qids with baseline, showing EASY/HARD/MIDDLE.
    """
    # Extract just the baseline metadata dict; if the provided blob is already
    # the metadata, use it directly.
    baseline_meta = baseline_blob.get("baseline", baseline_blob)

    head_qids = sorted([q for q, lab in llm_labels.items() if lab == "EASY"])
    tail_qids = sorted([q for q, lab in llm_labels.items() if lab == "HARD"])

    # Build EXACT minimal structure in the intended key order
    split_out = {
        "baseline": baseline_meta,
        "head_qids": head_qids,
        "tail_qids": tail_qids,
    }

    # Filename still includes model for convenience
    model_safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", llm_model)
    split_path = os.path.join(out_dir, f"split_llm_top20_{model_safe}.json")
    with open(split_path, "w") as f:
        json.dump(split_out, f, indent=2)

    # ---- CSV comparison ----
    baseline_head = set(baseline_blob.get("head_qids", []))
    baseline_tail = set(baseline_blob.get("tail_qids", []))

    csv_path = os.path.join(out_dir, f"comparison_llm_{model_safe}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "baseline_label", "llm_label", "query_text"])
        # Only rows that exist in both labelings (baseline and LLM)
        all_qids = (baseline_head | baseline_tail) & set(llm_labels.keys())
        for qid in sorted(all_qids):
            b = "HEAD" if qid in baseline_head else "TAIL"
            l_raw = llm_labels.get(qid, "")
            # Show LLM label as EASY/HARD/MIDDLE explicitly
            w.writerow([qid, b, l_raw, queries.get(qid, "")])

    return split_path, csv_path


# =========================
# ========= MAIN ==========
# =========================

def main():
    # Load baseline split (metric-based)
    baseline_blob, base_head, base_tail = load_baseline_split(CFG.BASELINE_SPLIT_PATH)
    print(f"[INFO] Loaded baseline split: {CFG.BASELINE_SPLIT_PATH}")
    print(f"       Head={len(base_head)}, Tail={len(base_tail)}")

    # Load queries from HF (like evaluation)
    print(f"[INFO] Loading queries from HF repo: {CFG.HF_REPO!r} ({CFG.SUB_CORPUS}) ...")
    queries = load_queries_from_hf(CFG.SUB_CORPUS, CFG.HF_REPO)
    print(f"[INFO] Loaded queries from HF (with qrels): {len(queries)}")

    # Classify ALL queries in the dataset (with qrels), not just the baseline overlap
    target_qids = sorted(queries.keys())
    print(f"[INFO] QIDs to classify: {len(target_qids)}")

    # Prepare client + cache
    client = make_client(CFG.LLM_BASE_URL, CFG.LLM_API_KEY)
    cache = load_cache(CFG.CACHE_PATH)

    # Classify
    llm_labels: Dict[str, str] = {}
    for i, qid in enumerate(target_qids, 1):
        if qid in cache:
            label = cache[qid]
        else:
            qtext = queries[qid]
            label = classify_query(
                client,
                CFG.LLM_MODEL,
                qtext,
                temperature=CFG.TEMPERATURE,
                max_tokens=CFG.MAX_TOKENS,
            )
            # Store exactly as EASY/HARD/MIDDLE
            cache[qid] = label
            if CFG.SLEEP_BETWEEN_CALLS > 0:
                time.sleep(CFG.SLEEP_BETWEEN_CALLS)
        llm_labels[qid] = label

        if i % 10 == 0 or i == len(target_qids):
            save_cache(CFG.CACHE_PATH, cache)
            print(f"[INFO] Progress: {i}/{len(target_qids)} cached...")

    # Quick counts
    n_easy = sum(1 for v in llm_labels.values() if v == "EASY")
    n_hard = sum(1 for v in llm_labels.values() if v == "HARD")
    n_mid  = sum(1 for v in llm_labels.values() if v == "MIDDLE")
    print(f"[INFO] Label counts: EASY={n_easy}, HARD={n_hard}, MIDDLE={n_mid}")

    # Compare vs baseline (ignoring MIDDLE)
    metrics = confusion_and_metrics(base_head, base_tail, llm_labels)
    print("\n=== Agreement summary (EASY/HARD only) ===")
    if metrics:
        for k, v in metrics.items():
            print(f"{k:>20}: {v}")
    else:
        print("No overlapping qids with EASY/HARD predictions to evaluate.")

    # Save outputs next to baseline split
    os.makedirs(CFG.OUTPUT_DIR, exist_ok=True)
    split_path, csv_path = save_llm_split(
        CFG.OUTPUT_DIR, baseline_blob, CFG.SUB_CORPUS, CFG.LLM_MODEL, llm_labels, queries, metrics
    )
    print(f"\n[OK] Wrote LLM split (minimal, EASY→head_qids, HARD→tail_qids, MIDDLE excluded): {split_path}")
    print(f"[OK] Wrote comparison CSV (overlap with baseline, shows EASY/HARD/MIDDLE): {csv_path}")
    print(f"[OK] Cache at: {CFG.CACHE_PATH}")


if __name__ == "__main__":
    main()
