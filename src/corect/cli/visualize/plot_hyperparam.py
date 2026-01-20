#!/usr/bin/env python3
"""
Hyperparameter sweep for any QPP metric in corect.qpp (up to 2 hyperparameters),
correlating the metric with Δ<delta_metric>@k between two corpus sizes.

Example:
  corect visualize plot-hyperparam \
      --metric integral_evt_safety \
      --base results/jina/passage/dim=1024/q=32/per_query/10000.jsonl \
      --other results/jina/passage/dim=1024/q=32/per_query/100000.jsonl \
      --k 100 \
      --delta-metric recall \
      --param window=500,1000,2000,4000,6000,8000 \
      --param growth_factor=10,50,100,500,1000,5000,10000 \
      --out resources/diagnostics/hparam_evt
"""

import inspect
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from corect import qpp

# Supported QPP metrics
METRIC_REGISTRY = {
    "integral_evt_safety": qpp.integral_evt_safety,
    "robust_integral_safety": qpp.robust_integral_safety,
    "w1_at_k": qpp.w1_at_k,
    "nqc": qpp.nqc,
    "wig": qpp.wig,
    "sigma_k": qpp.sigma_k,
}

# Optional default grids per metric (used if --param is omitted)
DEFAULT_PARAM_GRIDS = {
    "integral_evt_safety": {
        "window": [500, 1000, 2000, 4000, 6000, 8000],
        "growth_factor": [10, 50, 100, 500, 1000, 5000, 10000],
    },
    "robust_integral_safety": {
        "confusion_buffer": [100, 250, 500, 750],
        "noise_window": [500, 1000, 2000, 4000],
    },
    "w1_at_k": {
        "L": [10, 30, 50, 100],
        "W": [100, 300, 500, 1000],
    },
}


# ---- I/O Helpers ----

def load_jsonl(path: str) -> List[dict]:
    with open(path, "r") as f:
        return [json.loads(l) for l in f if l.strip()]


def pick_scores_vector(row: dict) -> np.ndarray:
    """Find a score-list field in the row. Use the longest available."""
    best_key, best_len = None, -1
    for k, v in row.items():
        if isinstance(v, list) and v and isinstance(v[0], (int, float)) and len(v) > best_len:
            if re.search(r"scores", k, re.I):
                best_key, best_len = k, len(v)
            elif best_key is None:
                best_key, best_len = k, len(v)
    if best_key is None:
        return np.array([], dtype=float)

    arr = np.asarray(row[best_key], dtype=float)

    if arr.size >= 2 and arr[0] < arr[1]:
        arr = np.sort(arr)[::-1]
    return arr


def spearman_safe(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 3:
        return np.nan
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return np.nan

    rx = pd.Series(x).rank(method="average").to_numpy()
    ry = pd.Series(y).rank(method="average").to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def parse_value(val: str) -> Any:
    """Best-effort parsing of CLI values into int / float / str."""
    val = val.strip()
    for cast in (int, float):
        try:
            return cast(val)
        except ValueError:
            continue
    return val


def parse_param_grid(param_args: List[str]) -> List[Tuple[str, List[Any]]]:
    """
    Parse CLI param specifications like ["window=500,1000", "growth=10,100"].
    Returns ordered list of (name, values).
    """
    grid = []
    for raw in param_args:
        if "=" not in raw:
            raise click.BadParameter(f"Invalid --param '{raw}'. Expected key=val1,val2,...")
        key, val_str = raw.split("=", 1)
        values = [parse_value(v) for v in val_str.split(",") if v.strip()]
        if not values:
            raise click.BadParameter(f"No values provided for parameter '{key}'.")
        grid.append((key.strip(), values))
    return grid


def parse_fixed_kwargs(kw_args: List[str]) -> Dict[str, Any]:
    """
    Parse fixed kwargs like ["offset=50", "eps=1e-9"].
    """
    kwargs = {}
    for raw in kw_args:
        if "=" not in raw:
            raise click.BadParameter(f"Invalid --kw '{raw}'. Expected key=value")
        key, val_str = raw.split("=", 1)
        kwargs[key.strip()] = parse_value(val_str)
    return kwargs


def filter_kwargs_for_metric(metric_func, metric_name: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Keep only kwargs accepted by the metric signature unless it has **kwargs.
    Raise if an unsupported kwarg is provided to avoid silent drops.
    """
    sig = inspect.signature(metric_func)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_var_kw:
        return kwargs

    allowed = set(sig.parameters.keys())
    filtered = {}
    for k, v in kwargs.items():
        if k in allowed:
            filtered[k] = v
        else:
            raise click.BadParameter(
                f"Metric '{metric_name}' does not accept parameter '{k}'. Allowed: {sorted(allowed)}"
            )
    return filtered


# ---- Sweep Logic ----

def compute_grid(
    base_rows: List[dict],
    other_rows: List[dict],
    k: int,
    delta_metric: str,
    param_grid: List[Tuple[str, List[Any]]],
    fixed_kwargs: Dict[str, Any],
    metric_name: str,
    metric_func,
    min_pairs: int = 10,
):
    bmap = {r["query_id"]: r for r in base_rows if r.get("query_id")}
    omap = {r["query_id"]: r for r in other_rows if r.get("query_id")}
    shared = sorted(set(bmap) & set(omap))

    rkey = f"{delta_metric}_at_{k}"
    base_rec = np.array([bmap[q].get(rkey, np.nan) for q in shared], float)
    other_rec = np.array([omap[q].get(rkey, np.nan) for q in shared], float)
    delta_rec = other_rec - base_rec

    base_scores = {q: pick_scores_vector(bmap[q]) for q in shared}

    if len(param_grid) > 2:
        raise click.BadParameter("At most two --param entries are supported for 2D heatmap.")
    axes = list(param_grid)
    if len(axes) == 0:
        axes = [("param1", [None])]
    if len(axes) == 1:
        axes.append(("param2", [None]))

    (p1_name, p1_vals), (p2_name, p2_vals) = axes

    M_corr = np.full((len(p1_vals), len(p2_vals)), np.nan, float)
    N_pairs = np.zeros((len(p1_vals), len(p2_vals)), int)

    for i, p1_val in enumerate(p1_vals):
        for j, p2_val in enumerate(p2_vals):
            metric_vals = []
            delta_vals = []

            for idx, q in enumerate(shared):
                scores = base_scores[q]
                if scores.size == 0:
                    continue

                kw = {"k": k, **fixed_kwargs}
                if p1_name not in ("param1", "param2"):
                    kw[p1_name] = p1_val
                if p2_name not in ("param1", "param2"):
                    kw[p2_name] = p2_val

                filtered_kw = filter_kwargs_for_metric(metric_func, metric_name, kw)
                val = metric_func(scores, **filtered_kw)
                d = delta_rec[idx]

                if np.isfinite(val) and np.isfinite(d):
                    metric_vals.append(val)
                    delta_vals.append(d)

            if len(metric_vals) >= min_pairs:
                corr = spearman_safe(np.array(metric_vals), np.array(delta_vals))
                M_corr[i, j] = corr
                N_pairs[i, j] = len(metric_vals)
            else:
                M_corr[i, j] = np.nan
                N_pairs[i, j] = len(metric_vals)

    return M_corr, N_pairs, shared, (p1_name, p1_vals), (p2_name, p2_vals)


def plot_heatmap(
    mat: np.ndarray,
    axis1: Tuple[str, List[Any]],
    axis2: Tuple[str, List[Any]],
    title: str,
    out_path: str,
):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    (p1_name, p1_vals), (p2_name, p2_vals) = axis1, axis2
    x_labels = [str(v) for v in p2_vals]
    y_labels = [str(v) for v in p1_vals]

    df = pd.DataFrame(mat, index=y_labels, columns=x_labels)

    plt.figure(figsize=(1.5 + 0.8 * len(p2_vals), 1.0 + 0.6 * len(p1_vals)))
    ax = sns.heatmap(
        df, cmap="coolwarm", annot=True, fmt="+.3f", center=0, cbar_kws={"label": "Spearman Correlation"}
    )
    ax.set_title(title)
    ax.set_xlabel(p2_name)
    ax.set_ylabel(p1_name)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def write_csv_summary(
    path: str,
    axis1: Tuple[str, List[Any]],
    axis2: Tuple[str, List[Any]],
    M_corr: np.ndarray,
    N_pairs: np.ndarray,
):
    rows = []
    (p1_name, p1_vals), (p2_name, p2_vals) = axis1, axis2
    for i, p1_val in enumerate(p1_vals):
        for j, p2_val in enumerate(p2_vals):
            rows.append(
                {
                    p1_name: p1_val,
                    p2_name: p2_val,
                    "spearman": None if np.isnan(M_corr[i, j]) else float(M_corr[i, j]),
                    "n_pairs": int(N_pairs[i, j]),
                }
            )
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


@click.command(name="plot-hyperparam")
@click.option("--metric", required=True, type=click.Choice(sorted(METRIC_REGISTRY.keys())), help="QPP metric from corect.qpp")
@click.option("--base", required=True, type=click.Path(exists=True, dir_okay=False), help="per_query JSONL for base size")
@click.option("--other", required=True, type=click.Path(exists=True, dir_okay=False), help="per_query JSONL for comparison size")
@click.option("--k", type=int, default=100, show_default=True, help="k for both delta metric and QPP metric")
@click.option("--delta-metric", default="recall", show_default=True, help="Base metric name used for delta (e.g., recall, ndcg)")
@click.option("--param", "params", multiple=True, help="Hyperparameter grid: name=val1,val2,... (up to 2 entries)")
@click.option("--kw", "kws", multiple=True, help="Fixed kwargs passed to the metric (name=value)")
@click.option("--min-pairs", type=int, default=10, show_default=True, help="Minimum paired points needed to compute correlation")
@click.option("--out", default="resources/diagnostics/hparam_evt", show_default=True, help="Output directory for plots/CSVs")
def plot_hyperparam(metric, base, other, k, delta_metric, params, kws, min_pairs, out):
    """Sweep hyperparameters for a QPP metric and correlate against Δ<delta_metric>@k."""
    if k <= 0:
        raise click.BadParameter("--k must be > 0")
    if min_pairs < 2:
        raise click.BadParameter("--min-pairs must be >= 2")

    metric_func = METRIC_REGISTRY[metric]

    param_grid = parse_param_grid(list(params)) if params else []
    fixed_kwargs = parse_fixed_kwargs(list(kws)) if kws else {}

    if not param_grid and metric in DEFAULT_PARAM_GRIDS:
        param_grid = list(DEFAULT_PARAM_GRIDS[metric].items())

    base_rows = load_jsonl(base)
    other_rows = load_jsonl(other)

    click.echo(f"Sweeping metric '{metric}' with {len(param_grid)} hyperparameter axes...")
    M_corr, N_pairs, shared, axis1, axis2 = compute_grid(
        base_rows,
        other_rows,
        k,
        delta_metric,
        param_grid,
        fixed_kwargs,
        metric,
        metric_func,
        min_pairs=min_pairs,
    )

    bname = Path(base).stem
    oname = Path(other).stem

    os.makedirs(out, exist_ok=True)
    title = f"{metric} vs Δ{delta_metric}@{k}\n[{bname} -> {oname}]"
    out_png = os.path.join(out, f"heatmap_{metric}_k{k}_{bname}_{oname}.png")
    out_csv = os.path.join(out, f"summary_{metric}_k{k}_{bname}_{oname}.csv")

    plot_heatmap(M_corr, axis1, axis2, title, out_png)
    write_csv_summary(out_csv, axis1, axis2, M_corr, N_pairs)

    if np.all(np.isnan(M_corr)):
        click.echo("No valid correlations found.")
    else:
        ij = np.nanargmax(M_corr)
        i, j = np.unravel_index(ij, M_corr.shape)
        best_val = M_corr[i, j]
        click.echo(f"\nDone. Output saved to {out}")
        click.echo("Best Configuration:")
        click.echo(f"  {axis1[0]}: {axis1[1][i]}")
        click.echo(f"  {axis2[0]}: {axis2[1][j]}")
        click.echo(f"  Spearman:   {best_val:+.4f}")


__all__ = ["plot_hyperparam"]
