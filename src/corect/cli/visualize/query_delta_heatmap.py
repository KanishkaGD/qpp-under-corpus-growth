#!/usr/bin/env python3
"""
Per-query delta heatmap for retrieval metrics (OTHER - BASE).

This reads per-query JSONL files (as produced by `corect` evaluation) and plots
a heatmap of Δmetric@k for a set of corpus sizes.

Example:
  corect visualize query-delta-heatmap \
    --base results/jina/passage/dim=1024/q=32/per_query/10000.jsonl \
    --other-dir results/jina/passage/dim=1024/q=32/per_query \
    --glob '*.jsonl' \
    --metric recall \
    --k 100 \
    --max-queries 200 \
    --out resources/diagnostics/query_delta_heatmap/jina_passage_recall100_base10k.png
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _parse_size(p: str) -> Optional[int]:
    stem = Path(p).stem
    m = re.findall(r"(\d[\d,_]*)", stem)
    if not m:
        return None
    raw = m[-1].replace("_", "").replace(",", "")
    try:
        return int(raw)
    except ValueError:
        return None


def _load_per_query_df(path: str) -> pd.DataFrame:
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if not rows or "query_id" not in rows[0]:
        raise click.ClickException(f"File '{path}' does not look like per-query JSONL (missing `query_id`).")

    df = pd.DataFrame(rows)
    df["query_id"] = df["query_id"].astype(str)
    df = df.set_index("query_id", drop=True)
    # Convert all non-list/dict columns to numeric where possible.
    for c in df.columns:
        if df[c].map(lambda v: isinstance(v, (list, dict))).any():
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _iter_other_files(other_dir: str, glob_pat: str, base_name: str) -> List[str]:
    p = Path(other_dir)
    if not p.exists() or not p.is_dir():
        return []
    out = [str(x) for x in sorted(p.glob(glob_pat)) if x.is_file() and x.name != base_name]
    return out


@dataclass(frozen=True)
class HeatmapSpec:
    metric: str
    k: int

    @property
    def key(self) -> str:
        m = str(self.metric).lower().strip()
        if m in {"recall", "ndcg"}:
            return f"{m}_at_{int(self.k)}"
        return f"{m}_at_{int(self.k)}"


@click.command(name="query-delta-heatmap")
@click.option("--base", "base_path", required=True, type=str, help="Base per_query JSONL (e.g., .../10000.jsonl).")
@click.option("--other", "other_paths", multiple=True, type=str, help="Other per_query JSONL(s). Repeatable.")
@click.option("--other-dir", default=None, type=str, help="Directory containing other per_query JSONL files.")
@click.option("--glob", "glob_pat", default="*.jsonl", show_default=True, help="Glob for other-dir (e.g., '*.jsonl').")
@click.option("--metric", type=click.Choice(["recall", "ndcg"], case_sensitive=False), default="recall", show_default=True)
@click.option("--k", type=int, default=100, show_default=True)
@click.option(
    "--show-query-ids/--hide-query-ids",
    default=False,
    show_default=True,
    help="Whether to show query IDs as y-axis labels (otherwise uses a simple 1..N index).",
)
@click.option(
    "--max-queries",
    type=int,
    default=200,
    show_default=True,
    help="Max queries to plot (sorted by |Δ| at the largest other size). Use 0 for all.",
)
@click.option(
    "--max-heatmap-height",
    type=float,
    default=14.0,
    show_default=True,
    help="Cap the heatmap figure height (inches) to avoid very tall plots.",
)
@click.option(
    "--heatmap-width",
    type=float,
    default=None,
    help="Optional explicit heatmap width (inches). If omitted, uses an automatic heuristic.",
)
@click.option(
    "--heatmap-height",
    type=float,
    default=None,
    help="Optional explicit heatmap height (inches). If omitted, uses an automatic heuristic (capped).",
)
@click.option(
    "--out",
    "out_path",
    type=str,
    default="resources/diagnostics/query_delta_heatmap/query_delta_heatmap.png",
    show_default=True,
    help="Output image path (.png/.pdf). Parent directories are created.",
)
@click.option(
    "--line/--no-line",
    "make_line",
    default=True,
    show_default=True,
    help="Also write a line plot of Δmetric@k summary across sizes.",
)
@click.option(
    "--line-mode",
    type=click.Choice(["per-query", "summary", "both"], case_sensitive=False),
    default="per-query",
    show_default=True,
    help="Line plot mode: one line per query, summary (mean/median/IQR), or both.",
)
@click.option(
    "--line-out",
    "line_out_path",
    type=str,
    default=None,
    help="Optional output path for the line plot (defaults to --out with '_line' suffix).",
)
@click.option(
    "--font-scale",
    type=float,
    default=1.3,
    show_default=True,
    help="Global font scaling for plots (seaborn context).",
)
@click.option("--dpi", type=int, default=200, show_default=True)
def query_delta_heatmap(
    base_path: str,
    other_paths: Tuple[str, ...],
    other_dir: Optional[str],
    glob_pat: str,
    metric: str,
    k: int,
    show_query_ids: bool,
    max_queries: int,
    max_heatmap_height: float,
    heatmap_width: Optional[float],
    heatmap_height: Optional[float],
    out_path: str,
    make_line: bool,
    line_mode: str,
    line_out_path: Optional[str],
    font_scale: float,
    dpi: int,
):
    """
    Plot a heatmap of per-query Δmetric@k across corpus sizes (OTHER - BASE).
    """
    sns.set_theme(style="white")
    sns.set_context("talk", font_scale=max(0.5, float(font_scale)))

    spec = HeatmapSpec(metric=metric, k=k)
    base_df = _load_per_query_df(base_path)
    key = spec.key
    if key not in base_df.columns:
        raise click.ClickException(f"Key '{key}' not found in base file: {base_path}")

    others: List[str] = list(other_paths)
    if other_dir:
        others.extend(_iter_other_files(other_dir, glob_pat=glob_pat, base_name=Path(base_path).name))
    # Dedup while preserving order.
    seen = set()
    others = [p for p in others if not (p in seen or seen.add(p))]
    if not others:
        raise click.ClickException("No other files provided. Use --other or --other-dir.")

    # Load and keep only files that have the key and a parseable size.
    other_items: List[Tuple[int, str, pd.DataFrame]] = []
    for p in others:
        size = _parse_size(p)
        if size is None:
            continue
        df = _load_per_query_df(p)
        if key not in df.columns:
            continue
        other_items.append((int(size), str(p), df))
    if not other_items:
        raise click.ClickException(f"No other files with key '{key}' were found.")

    other_items.sort(key=lambda t: t[0])

    # Build delta matrix over shared queries.
    shared = base_df.index
    for _, _, odf in other_items:
        shared = shared.intersection(odf.index)
    if shared.size < 3:
        raise click.ClickException("Too few shared queries across base and other files.")

    base_size = _parse_size(base_path)
    if base_size is None or base_size <= 0:
        raise click.ClickException(f"Could not parse base corpus size from filename: {base_path}")

    base_vec = pd.to_numeric(base_df.loc[shared, key], errors="coerce")
    cols: Dict[str, pd.Series] = {}
    col_names: List[str] = []
    col_labels: List[str] = []
    for size, _, odf in other_items:
        ovec = pd.to_numeric(odf.loc[shared, key], errors="coerce")
        delta = ovec - base_vec
        factor = int(round(float(size) / float(base_size)))
        cname = f"{factor}"
        col_labels.append(f"x{factor}")
        col_names.append(cname)
        cols[cname] = delta

    M = pd.DataFrame(cols, index=shared, columns=col_names)
    # Drop queries with all-NaN deltas.
    M = M.loc[M.notna().any(axis=1)]
    if M.empty:
        raise click.ClickException("No finite delta values after alignment.")

    # Pick which queries to plot.
    if int(max_queries) > 0 and M.shape[0] > int(max_queries):
        last_col = M.columns[-1]
        order = M[last_col].abs().sort_values(ascending=False).index
        M = M.loc[order[: int(max_queries)]]
    else:
        # Default ordering: by |Δ| at largest size, then by id.
        last_col = M.columns[-1]
        M = M.loc[M[last_col].abs().sort_values(ascending=False).index]

    if not show_query_ids:
        # Replace query IDs with a simple index for plotting.
        M = M.copy()
        M.index = np.arange(1, M.shape[0] + 1)

    # Y tick labels: show query IDs only when small; otherwise show a lightweight numeric index.
    if show_query_ids and (M.shape[0] <= 80):
        yticklabels: bool | List[str] = True
        y_label = "Query ID"
    else:
        # Only show every 5th index label (5, 10, 15, ...).
        labels = [str(i) if (int(i) % 5 == 0) else "" for i in M.index.tolist()]
        yticklabels = labels
        y_label = "Query #"

    # Plot
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    auto_w = max(8.0, 0.55 * len(M.columns) + 4.0)
    auto_h = max(6.0, 0.18 * len(M.index) + 2.5)
    cap_h = float(max_heatmap_height)
    if cap_h > 0:
        auto_h = min(auto_h, cap_h)
    w = float(heatmap_width) if heatmap_width is not None else auto_w
    h = float(heatmap_height) if heatmap_height is not None else auto_h
    plt.figure(figsize=(w, h))
    ax = sns.heatmap(
        M,
        cmap="RdBu_r",
        center=0.0,
        robust=True,
        cbar_kws={"label": rf"$\Delta$ {metric.lower()}@{int(k)} (other - base)"},
        yticklabels=yticklabels,
    )
    ax.set_xlabel("Growth Multiplier")
    ax.set_ylabel(y_label)
    title = f"Per-query Δ{metric.lower()}@{int(k)} to base corpus"
    ax.set_title(title)
    ax.tick_params(axis="x", labelrotation=0)
    if col_labels:
        ax.set_xticklabels(col_labels, rotation=0)
    plt.tight_layout()
    plt.savefig(out_p, dpi=int(dpi))
    click.echo(f"Wrote: {out_p}")

    if make_line:
        if line_out_path:
            line_p = Path(line_out_path)
        else:
            line_p = out_p.with_name(out_p.stem + "_line" + out_p.suffix)
        line_p.parent.mkdir(parents=True, exist_ok=True)

        sizes = [int(c) for c in M.columns]
        mode = str(line_mode).lower().strip()

        plt.figure(figsize=(9.0, 5.0))
        plt.axhline(0.0, color="#667085", linewidth=1.0, alpha=0.8)

        if mode in {"per-query", "both"}:
            x = np.asarray(sizes, dtype=float)
            y = M.to_numpy(dtype=float)
            # Spaghetti plot: one line per query (row).
            for i in range(y.shape[0]):
                plt.plot(x, y[i, :], color="#2563eb", alpha=0.08, linewidth=0.8)
            # Also overlay the mean for readability.
            mean_line = np.nanmean(y, axis=0)
            plt.plot(x, mean_line, color="#111827", linewidth=2.0, label="Mean Δ")

        if mode in {"summary", "both"}:
            means = [float(np.nanmean(M[c].to_numpy(dtype=float))) for c in M.columns]
            medians = [float(np.nanmedian(M[c].to_numpy(dtype=float))) for c in M.columns]
            q25 = [float(np.nanpercentile(M[c].to_numpy(dtype=float), 25)) for c in M.columns]
            q75 = [float(np.nanpercentile(M[c].to_numpy(dtype=float), 75)) for c in M.columns]
            plt.fill_between(sizes, q25, q75, color="#7aa6ff", alpha=0.25, label="IQR (25–75%)")
            plt.plot(sizes, means, marker="o", linewidth=2.0, label="Mean Δ")
            plt.plot(sizes, medians, marker="s", linewidth=1.8, linestyle="--", label="Median Δ")

        plt.xlabel("Growth Multiplier")
        plt.ylabel(f"Δ{metric.lower()}@{int(k)} (other - base)")
        plt.title(f"Δ{metric.lower()}@{int(k)} vs base ({Path(base_path).name})")
        plt.legend(loc="best", frameon=True)
        plt.tight_layout()
        plt.savefig(line_p, dpi=int(dpi))
        click.echo(f"Wrote: {line_p}")


__all__ = ["query_delta_heatmap"]
