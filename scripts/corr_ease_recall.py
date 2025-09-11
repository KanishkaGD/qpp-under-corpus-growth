# scripts/corr_ease_recall.py
import argparse, json, numpy as np, pandas as pd
from pathlib import Path

def load_jsonl(p):
    with open(p, "r") as f:
        return [json.loads(line) for line in f]

def spearman(x, y):
    rx = pd.Series(x).rank(method="average")
    ry = pd.Series(y).rank(method="average")
    return float(np.corrcoef(rx, ry)[0, 1])

def main():
    ap = argparse.ArgumentParser(description="Spearman(ease@100, recall@k) on 10k set")
    ap.add_argument("--perq", required=True,
                    help="per_query JSONL path, e.g. results/jina/passage/dim=1024/q=16_casting/per_query/10000.jsonl")
    ap.add_argument("--ease-field", default="ease_at_100",
                    help="field name for ease (default: ease_at_100). Fallbacks: ease_at_200 or 1 - score_entropy_at_100")
    ap.add_argument("--ks", default="1,5,10,30,50,75,100",
                    help="comma-separated list of k values")
    args = ap.parse_args()

    rows = load_jsonl(args.perq)
    ks = [int(x) for x in args.ks.split(",")]

    # Find / synthesize the ease values
    ease_field = args.ease_field
    if ease_field not in rows[0]:
        # try common fallbacks
        if "ease_at_200" in rows[0]:
            ease_field = "ease_at_200"
            print(f"[info] {args.ease_field} not found; using ease_at_200.")
        elif "score_entropy_at_100" in rows[0]:
            # synthesize ease = 1 - entropy
            for r in rows:
                r["ease_at_100_from_entropy"] = 1.0 - float(r["score_entropy_at_100"])
            ease_field = "ease_at_100_from_entropy"
            print(f"[info] {args.ease_field} not found; using 1 - score_entropy_at_100.")
        else:
            raise KeyError(f"Ease field '{args.ease_field}' not found and no fallback present.")

    # Collect ease values (only rows with finite numbers)
    ease = []
    mask = []
    for r in rows:
        v = r.get(ease_field, None)
        ok = v is not None and np.isfinite(v)
        ease.append(float(v) if ok else np.nan)
        mask.append(ok)
    ease = np.array(ease)

    print(f"\nFile: {Path(args.perq)}")
    print(f"Using ease field: {ease_field}\n")
    print("  k    Spearman(ease, recall@k)    n_pairs")
    print(" ----  --------------------------  -------")

    for k in ks:
        rkey = f"recall_at_{k}"
        if rkey not in rows[0]:
            print(f" {k:>4}  (missing '{rkey}' in file)        ---")
            continue

        rec = np.array([float(r.get(rkey, np.nan)) for r in rows])
        valid = np.isfinite(ease) & np.isfinite(rec)
        n = int(valid.sum())
        if n < 3:
            print(f" {k:>4}  insufficient data                  {n}")
            continue

        corr = spearman(ease[valid], rec[valid])
        print(f" {k:>4}         {corr:>+0.4f}                 {n}")

if __name__ == "__main__":
    main()
