#!/usr/bin/env python3
"""
Plot per-query score curves for a random sample of queries from a per-query JSONL file.

Example:
  corect visualize query-score-dists \
      --per-query results/jina/passage/dim=1024/q=32/per_query/100000.jsonl \
      --num-queries 10 \
      --depth 1000 \
      --out resources/diagnostics/query_score_dists_100k.png
"""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence

import click
import matplotlib.pyplot as plt
import numpy as np


def _iter_jsonl(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise click.ClickException(f"Invalid JSON at {path}:{line_num}") from e


def _pick_scores_vector(row: dict, scores_key: Optional[str]) -> np.ndarray:
    if scores_key:
        v = row.get(scores_key)
        if isinstance(v, list) and (not v or isinstance(v[0], (int, float))):
            return np.asarray(v, dtype=float)
        return np.asarray([], dtype=float)

    best_key: Optional[str] = None
    best_len = -1
    for k, v in row.items():
        if not (isinstance(v, list) and v and isinstance(v[0], (int, float))):
            continue
        if len(v) > best_len:
            best_key, best_len = k, len(v)
    if best_key is None:
        return np.asarray([], dtype=float)
    return np.asarray(row[best_key], dtype=float)


@dataclass(frozen=True)
class SampledQuery:
    query_id: str
    scores: np.ndarray
    base_recall: float
    base_ndcg: float
    base_sort_value: float
    other_recall: float | None = None
    other_ndcg: float | None = None
    other_sort_value: float | None = None

    @property
    def delta_recall(self) -> float | None:
        if self.other_recall is None:
            return None
        if not (np.isfinite(self.base_recall) and np.isfinite(self.other_recall)):
            return np.nan
        return float(self.other_recall - self.base_recall)

    @property
    def delta_ndcg(self) -> float | None:
        if self.other_ndcg is None:
            return None
        if not (np.isfinite(self.base_ndcg) and np.isfinite(self.other_ndcg)):
            return np.nan
        return float(self.other_ndcg - self.base_ndcg)

    @property
    def delta_sort_value(self) -> float | None:
        if self.other_sort_value is None:
            return None
        if not (np.isfinite(self.base_sort_value) and np.isfinite(self.other_sort_value)):
            return np.nan
        return float(self.other_sort_value - self.base_sort_value)


def _get_float(row: dict, key: str) -> float:
    v = row.get(key)
    if v is None:
        return float("nan")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _reservoir_sample_rows(
    rows: Iterable[dict],
    *,
    n: int,
    rng: random.Random,
    scores_key: Optional[str],
    recall_key: str,
    ndcg_key: str,
    sort_metric_key: str,
) -> List[SampledQuery]:
    if n <= 0:
        return []

    reservoir: List[SampledQuery] = []
    seen = 0
    for row in rows:
        seen += 1
        qid = row.get("query_id")
        if qid is None:
            continue
        scores = _pick_scores_vector(row, scores_key)
        if scores.size == 0:
            continue
        item = SampledQuery(
            query_id=str(qid),
            scores=scores,
            base_recall=_get_float(row, recall_key),
            base_ndcg=_get_float(row, ndcg_key),
            base_sort_value=_get_float(row, sort_metric_key),
        )

        if len(reservoir) < n:
            reservoir.append(item)
            continue
        j = rng.randrange(seen)
        if j < n:
            reservoir[j] = item

    return reservoir


def _index_other_fields(
    other_rows: Iterable[dict],
    *,
    qids: set[str],
    keys: Sequence[str],
) -> dict[str, dict[str, float]]:
    keys = list(keys)
    out: dict[str, dict[str, float]] = {}
    for row in other_rows:
        qid = row.get("query_id")
        if qid is None:
            continue
        qid_s = str(qid)
        if qid_s not in qids:
            continue
        out[qid_s] = {k: _get_float(row, k) for k in keys}
        if len(out) == len(qids):
            break
    return out


def _extract_corpus_size_label(path: Path) -> str | None:
    m = re.search(r"(\d[\d,_]*)", path.stem)
    if not m:
        return None
    return m.group(1).replace("_", "").replace(",", "")


def _resolve_metric_key(metric: str, k: int) -> str:
    metric = metric.strip()
    if metric == "":
        raise click.ClickException("--sort-by cannot be empty.")
    if metric.lower() in {"recall", "ndcg", "precision", "map", "mrr", "hit"}:
        return f"{metric.lower()}_at_{k}"
    return metric


def _plot_score_curves(
    samples: List[SampledQuery],
    *,
    depth: int,
    mode: str,
    k: int,
    base_label: str,
    other_label: str | None,
    out_path: Path,
    title: Optional[str],
    sharey: bool,
):
    if not samples:
        raise click.ClickException("No sampled queries with score lists found.")
    depth = int(depth)
    if depth <= 0:
        raise click.ClickException("--depth must be a positive integer.")

    n = len(samples)
    ncols = min(5, n)
    nrows = int(math.ceil(n / ncols))

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(4.0 * ncols, 2.6 * nrows),
        sharey=sharey,
    )
    if not isinstance(axes, np.ndarray):
        axes = np.asarray([axes])
    axes = axes.reshape(-1)

    for ax in axes[n:]:
        ax.axis("off")

    for i, (ax, sample) in enumerate(zip(axes, samples)):
        s = np.asarray(sample.scores, dtype=float).ravel()
        if s.size == 0:
            ax.axis("off")
            continue
        if s.size >= 2 and s[0] < s[1]:
            s = np.sort(s)[::-1]
        d = min(depth, int(s.size))
        y = s[:d]
        if mode == "curve":
            x = np.arange(1, d + 1)
            ax.plot(x, y, linewidth=1.2)
        elif mode == "hist":
            ax.hist(y, bins=50, alpha=0.75, edgecolor="black", linewidth=0.5)
        else:
            raise click.ClickException(f"Unsupported --mode '{mode}'")

        base_recall = sample.base_recall
        base_ndcg = sample.base_ndcg
        title_parts = [f"qid={sample.query_id}"]
        if other_label is None:
            title_parts.append(f"{base_label}: r@{k}={base_recall:.3f}, n@{k}={base_ndcg:.3f}")
        else:
            dr = sample.delta_recall
            dn = sample.delta_ndcg
            dr_s = "NA" if dr is None else ("nan" if np.isnan(dr) else f"{dr:+.3f}")
            dn_s = "NA" if dn is None else ("nan" if np.isnan(dn) else f"{dn:+.3f}")
            title_parts.append(f"Δ({other_label}-{base_label}): r@{k}={dr_s}, n@{k}={dn_s}")

        ax.set_title("\n".join(title_parts), fontsize=9)
        ax.set_xlabel("rank" if mode == "curve" else "score")
        ax.set_ylabel("score" if mode == "curve" else "count")
        ax.grid(True, linestyle=":", alpha=0.5)

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


@click.command(name="query-score-dists")
@click.option(
    "--per-query",
    "per_query_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Per-query JSONL file (one row per query with `query_id` and a scores list such as `scores_top9000`).",
)
@click.option(
    "--scores-key",
    type=str,
    default="scores_top9000",
    show_default=True,
    help="Which JSON field contains the per-query score list. Use '' to auto-detect the longest numeric list.",
)
@click.option(
    "--num-queries",
    type=int,
    default=10,
    show_default=True,
    help="How many queries to randomly sample.",
)
@click.option(
    "--other-per-query",
    "other_per_query_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Optional other per-query JSONL to compute Δrecall and Δndcg against (OTHER - BASE).",
)
@click.option(
    "--k",
    type=int,
    default=100,
    show_default=True,
    help="Depth k for Δrecall@k and Δndcg@k (uses keys recall_at_<k> and ndcg_at_<k>).",
)
@click.option(
    "--sort-by",
    type=str,
    default=None,
    help=(
        "Sort plots by a retrieval metric. Use 'recall'/'ndcg'/etc. to sort by <metric>_at_<k>, "
        "or pass a full per-query key like 'precision_at_20'. Defaults to 'recall' when --other-per-query is set."
    ),
)
@click.option(
    "--sort-mode",
    type=click.Choice(["delta", "base"], case_sensitive=False),
    default=None,
    help="Sort by OTHER-BASE (delta) or BASE values. Default: delta if --other-per-query else base.",
)
@click.option(
    "--sort-direction",
    type=click.Choice(["asc", "desc"], case_sensitive=False),
    default=None,
    help="Sort direction. Default: asc for delta (drops first), desc for base.",
)
@click.option(
    "--seed",
    type=int,
    default=0,
    show_default=True,
    help="Random seed for reproducible sampling (use -1 for non-deterministic).",
)
@click.option(
    "--depth",
    type=int,
    default=1000,
    show_default=True,
    help="Plot scores up to this rank depth (i.e., first N elements of the scores list).",
)
@click.option(
    "--mode",
    type=click.Choice(["curve", "hist"], case_sensitive=False),
    default="curve",
    show_default=True,
    help="Plot per-query score curve or histogram over the first --depth scores.",
)
@click.option(
    "--sharey/--no-sharey",
    default=True,
    show_default=True,
    help="Share Y-axis across subplots for comparability.",
)
@click.option(
    "--title",
    type=str,
    default=None,
    help="Optional figure title.",
)
@click.option(
    "--out",
    "out_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("resources/diagnostics/query_score_distributions.png"),
    show_default=True,
    help="Output image path (PNG).",
)
def query_score_distributions(
    per_query_path: Path,
    scores_key: str,
    num_queries: int,
    other_per_query_path: Path | None,
    k: int,
    sort_by: str | None,
    sort_mode: str | None,
    sort_direction: str | None,
    seed: int,
    depth: int,
    mode: str,
    sharey: bool,
    title: Optional[str],
    out_path: Path,
):
    """
    Randomly sample queries from a per-query results JSONL and plot score distributions.
    """
    if k <= 0:
        raise click.ClickException("--k must be a positive integer.")
    recall_key = f"recall_at_{k}"
    ndcg_key = f"ndcg_at_{k}"

    sort_by_effective = sort_by
    if sort_by_effective is None and other_per_query_path is not None:
        sort_by_effective = "recall"

    sort_metric_key = (
        _resolve_metric_key(sort_by_effective, k)
        if sort_by_effective is not None
        else recall_key
    )

    rng = random.Random(None if seed == -1 else seed)
    key = scores_key.strip()
    key_opt: Optional[str] = None if key == "" else key

    samples = _reservoir_sample_rows(
        _iter_jsonl(per_query_path),
        n=num_queries,
        rng=rng,
        scores_key=key_opt,
        recall_key=recall_key,
        ndcg_key=ndcg_key,
        sort_metric_key=sort_metric_key,
    )
    if len(samples) < num_queries:
        click.echo(
            f"Warning: sampled {len(samples)} queries (requested {num_queries})."
        )

    base_label = _extract_corpus_size_label(per_query_path) or "BASE"
    other_label: str | None = None
    if other_per_query_path is not None:
        other_label = _extract_corpus_size_label(other_per_query_path) or "OTHER"
        qids = {s.query_id for s in samples}
        other_index = _index_other_fields(
            _iter_jsonl(other_per_query_path),
            qids=qids,
            keys=[recall_key, ndcg_key, sort_metric_key],
        )
        missing = len(qids) - len(other_index)
        if missing > 0:
            click.echo(
                f"Warning: {missing}/{len(qids)} sampled qids not found in {other_per_query_path.name}."
            )
        if other_index:
            samples = [
                SampledQuery(
                    query_id=s.query_id,
                    scores=s.scores,
                    base_recall=s.base_recall,
                    base_ndcg=s.base_ndcg,
                    base_sort_value=s.base_sort_value,
                    other_recall=other_index.get(s.query_id, {}).get(recall_key),
                    other_ndcg=other_index.get(s.query_id, {}).get(ndcg_key),
                    other_sort_value=other_index.get(s.query_id, {}).get(sort_metric_key),
                )
                for s in samples
            ]

    if sort_by_effective is not None:
        sort_mode_effective = (sort_mode or ("delta" if other_per_query_path else "base")).lower()
        if sort_mode_effective == "delta" and other_per_query_path is None:
            raise click.ClickException("--sort-mode delta requires --other-per-query.")
        sort_dir_effective = (sort_direction or ("asc" if sort_mode_effective == "delta" else "desc")).lower()

        def _sort_key(s: SampledQuery):
            v: float | None
            if sort_mode_effective == "delta":
                v = s.delta_sort_value
            else:
                v = s.base_sort_value
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return (1, 0.0, s.query_id)  # missing -> last
            return (0, float(v), s.query_id)

        reverse = sort_dir_effective == "desc"
        samples = sorted(samples, key=_sort_key, reverse=reverse)

    if title is None:
        title = f"{per_query_path.name} (n={len(samples)}, depth={depth}, mode={mode})"

    _plot_score_curves(
        samples,
        depth=depth,
        mode=mode.lower(),
        k=k,
        base_label=base_label,
        other_label=other_label,
        out_path=out_path,
        title=title,
        sharey=sharey,
    )
    click.echo(f"Wrote {out_path}")
