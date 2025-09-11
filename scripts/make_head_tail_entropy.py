# scripts/make_head_tail_entropy.py
import argparse, json, pathlib

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True,
                    help="per_query JSONL, e.g. results/<model>/<sub>/dim=1024/q=16_casting/per_query/10000.jsonl")
    ap.add_argument("--field", default="ease_at_200",
                    help="Which per-query field to rank by (ease_at_200 or score_entropy_at_200)")
    ap.add_argument("--pct", type=float, default=0.20, help="Head/Tail percentile (e.g., 0.2)")
    ap.add_argument("--out", required=True, help="Output split.json path")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.base)]
    rows = [r for r in rows if r.get(args.field) is not None]

    if not rows:
        raise SystemExit(f"No rows with field {args.field} in {args.base}")

    # Higher ease = easier; for entropy, reverse the sort.
    reverse = not args.field.startswith("score_entropy")
    rows.sort(key=lambda r: r[args.field], reverse=reverse)

    n = len(rows)
    k = max(1, int(n * args.pct))
    head = [r["query_id"] for r in rows[:k]]
    tail = [r["query_id"] for r in rows[-k:]]

    out = {
        "baseline": {"metric": args.field, "k": k, "total": n},
        "head_qids": head,
        "tail_qids": tail,
    }
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"Wrote: {args.out} (head={len(head)}, tail={len(tail)}, total={n})")

if __name__ == "__main__":
    main()