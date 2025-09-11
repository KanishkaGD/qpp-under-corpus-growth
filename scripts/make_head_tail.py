# scripts/make_head_tail.py
import json, math, pathlib

BASE = "results/jina/passage/dim=1024/q=32/per_query/10000.jsonl"
rows = [json.loads(l) for l in open(BASE)]
rows = [r for r in rows if r.get("recall_at_10") is not None]  # or recall_at_100
rows.sort(key=lambda r: r["recall_at_10"], reverse=True)

n = len(rows)
k = max(1, n // 5)  # quintiles; adjust as you like

# Non-overlapping splits, robust for small n
if 2 * k <= n:
    head_rows = rows[:k]
    middle_rows = rows[k:n - k]
    tail_rows = rows[-k:]
else:
    # If the dataset is too small for symmetric head/tail without overlap,
    # put everything after head into tail and leave middle empty.
    head_rows = rows[:k]
    middle_rows = []
    tail_rows = rows[k:]

head = [r["query_id"] for r in head_rows]
middle = [r["query_id"] for r in middle_rows]
tail = [r["query_id"] for r in tail_rows]

out = {
    "baseline": {"dataset_size": 100000, "dim": 1024, "q": "32_casting", "metric": "recall_at_10"},
    "head_qids": head,
    "middle_qids": middle,
    "tail_qids": tail,
    "counts": {"head": len(head), "middle": len(middle), "tail": len(tail), "total": n},
}

path = pathlib.Path("resources/head_middle_tail/JinaV3Wrapper/passage")
path.mkdir(parents=True, exist_ok=True)
json.dump(out, open(path / "split_middle.json", "w"), indent=2)