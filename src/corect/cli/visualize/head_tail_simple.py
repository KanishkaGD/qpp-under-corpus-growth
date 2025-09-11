# src/corect/cli/visualize/head_tail_simple.py
import json, os
from typing import Iterable, List, Tuple, Dict, Set

import click
import numpy as np
import matplotlib.pyplot as plt

from corect.config import RESOURCES_FOLDER

def _load_split(path: str) -> Tuple[List[str], List[str], List[str]]:
    """
    Returns (head_ids, middle_ids, tail_ids).
    If middle_qids is absent, returns an empty list for middle.
    """
    data = json.load(open(path))
    head = list(dict.fromkeys(data.get("head_qids", [])))
    tail = list(dict.fromkeys(data.get("tail_qids", [])))
    middle = list(dict.fromkeys(data.get("middle_qids", [])))
    return head, middle, tail

def _load_per_query(model: str, sub: str, dim: int, quant: str, N: int) -> List[dict]:
    fp = os.path.join("results", model, sub, f"dim={dim}", f"q={quant}", "per_query", f"{N}.jsonl")
    if not os.path.exists(fp):
        return []
    with open(fp) as f:
        return [json.loads(l) for l in f]

def _group_vals(rows: List[dict], qids: Set[str], key: str) -> List[float]:
    vals = []
    if not qids:
        return vals
    for r in rows:
        if r.get("query_id") in qids:
            v = r.get(key)
            if v is not None:
                vals.append(float(v))
    return vals

@click.command()
@click.argument("model_name")  # e.g., "jina"
@click.argument("sub_corpus", type=click.Choice(["passage", "document"]))
@click.option("--split", type=click.Path(exists=True, dir_okay=False), required=True,
              help="Path to split.json with head_qids, tail_qids, and optionally middle_qids.")
@click.option("--metric", type=click.Choice(["recall_at_5","recall_at_10", "recall_at_100","ndcg_at_10", "ndcg_at_100"]),
              default="recall_at_10", show_default=True)
@click.option("--quant", default="32", show_default=True,
              help="Quant key as it appears on disk (e.g., your folders use q=32).")
@click.option("--dim", multiple=True, type=int, default=(1024,), show_default=True,
              help="Repeat to include multiple dims: --dim 32 --dim 64 ...")
@click.option("--sizes", multiple=True, type=int,
              help="List of corpus sizes N. If omitted, we use the intersection of Ns available across all dims.")
def head_tail_simple(model_name: str, sub_corpus: str, split: str,
                     metric: str, quant: str, dim: Iterable[int], sizes: Iterable[int]):
    """
    If one --dim: a single figure with Head, Middle & Tail lines for that dim.
    If multiple --dim: ONE combined figure with 3*#dims lines (Head solid, Middle dash-dot, Tail dashed),
    X = corpus size N (log), Y = metric mean.
    Matches paths like:
    results/<model>/<sub>/dim=<dim>/q=<quant>/per_query/<N>.jsonl
    """
    head_ids, middle_ids, tail_ids = _load_split(split)
    HEAD, MIDDLE, TAIL = set(head_ids), set(middle_ids), set(tail_ids)
    dims = list(dim)

    # ----- choose Ns -----
    if sizes:
        Ns = sorted(list(sizes))
    else:
        # intersection of available Ns across dims (so every line has data for all Xs)
        per_dim_ns: Dict[int, Set[int]] = {}
        for d in dims:
            base_dir = os.path.join("results", model_name, sub_corpus, f"dim={d}", f"q={quant}", "per_query")
            if os.path.isdir(base_dir):
                avail = {int(fn[:-6]) for fn in os.listdir(base_dir) if fn.endswith(".jsonl") and fn[:-6].isdigit()}
                per_dim_ns[d] = avail
            else:
                per_dim_ns[d] = set()
        Ns = sorted(list(set.intersection(*(s for s in per_dim_ns.values())))) if per_dim_ns else []
    if not Ns:
        click.echo("No corpus sizes found. Provide --sizes or generate per_query files first.", err=True)
        return

    # ----- compute means -----
    # means[dim] = (xs, head_means, middle_means, tail_means)
    means: Dict[int, Tuple[List[int], List[float], List[float], List[float]]] = {}
    for d in dims:
        xs, head_means, mid_means, tail_means = [], [], [], []
        for N in Ns:
            rows = _load_per_query(model_name, sub_corpus, d, quant, N)
            h_vals = _group_vals(rows, HEAD, metric)
            m_vals = _group_vals(rows, MIDDLE, metric)
            t_vals = _group_vals(rows, TAIL, metric)
            xs.append(N)
            head_means.append(float(np.mean(h_vals)) if h_vals else np.nan)
            mid_means.append(float(np.mean(m_vals)) if m_vals else np.nan)
            tail_means.append(float(np.mean(t_vals)) if t_vals else np.nan)
        means[d] = (xs, head_means, mid_means, tail_means)

    out_dir = os.path.join(RESOURCES_FOLDER, "head_tail_simple", model_name, sub_corpus, metric)
    os.makedirs(out_dir, exist_ok=True)
    name_dims = "-".join(str(d) for d in sorted(dims))
    out_path = os.path.join(out_dir, f"dims={name_dims}_q={quant}.png")

    # ----- plotting -----
    plt.figure(figsize=(7.5, 5.0))

    # Fixed color per dim (Head/Middle/Tail share it)
    palette = plt.rcParams['axes.prop_cycle'].by_key().get('color', [])
    if not palette:
        palette = [f"C{i}" for i in range(10)]

    for idx, d in enumerate(sorted(dims)):
        xs, h, m, t = means[d]
        color = palette[idx % len(palette)]
        # Solid = Head, Dash-dot = Middle, Dashed = Tail, same color
        plt.plot(xs, h, marker="o", label=f"Head · dim={d}", color=color)
        if any(np.isfinite(mv) for mv in m):
            plt.plot(xs, m, marker="o", linestyle="-.", label=f"Middle · dim={d}", color=color)
        plt.plot(xs, t, marker="o", linestyle="--", label=f"Tail · dim={d}", color=color)

    plt.xscale("log")
    plt.xticks(Ns, [f"{n:,}" for n in Ns], rotation=20)
    plt.ylabel(metric.replace("_", " ").upper())
    plt.xlabel("Corpus size N (log scale)")
    plt.title(f"{model_name} · {sub_corpus} · q={quant}")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
