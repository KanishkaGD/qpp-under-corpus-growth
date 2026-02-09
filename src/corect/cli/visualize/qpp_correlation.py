#!/usr/bin/env python3
"""
Compute classical QPP correlations: X(query) vs Y(query) on a single BASE per-query run.

This differs from qpp-delta-corr which correlates X(query) with Δmetric(query) between two runs.

Input:
  - BASE per-query JSONL created by evaluation (one row per query with `query_id`).

Measures:
  - By default, computes a few score-based measures from the score list in the JSONL rows.
  - You can also pass any per-query field from the JSONL via `--measure <key>` (supports `{k}` placeholder),
    e.g. `--measure uef_nqc_at_k{k}`.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from corect import qpp


DEFAULT_MEASURES = ("max_score", "wig", "nqc", "smv", "rsd")

# Convenience aliases: measure name -> per-query field template in the JSONL rows.
# Use "{k}" for keys that are parameterized by k.
ALIAS_TO_FIELD_TEMPLATE: Dict[str, str] = {
    "wig": "wig_at_k{k}",
    "nqc": "nqc_at_k{k}",
    "smv": "smv_at_k{k}",
    "sigma_k": "sigma_k_at_k{k}",
    "uef_wig": "uef_wig_at_k{k}",
    "uef_nqc": "uef_nqc_at_k{k}",
    "uef_smv": "uef_smv_at_k{k}",
}


def load_jsonl(path: str) -> List[dict]:
    with open(path, "r") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_per_query_rows(path: str) -> List[dict]:
    p = Path(path)
    if p.suffix.lower() != ".jsonl":
        raise click.ClickException("This command expects a per-query .jsonl file.")
    rows = load_jsonl(str(p))
    if not rows:
        raise click.ClickException(f"No rows loaded from '{path}'.")
    if not isinstance(rows[0], dict) or "query_id" not in rows[0]:
        raise click.ClickException(
            f"File '{path}' does not look like per-query JSONL (missing `query_id`)."
        )
    return rows


def pick_scores_vector(row: dict) -> np.ndarray:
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


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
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


def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = x.size
    if n < 3:
        return np.nan
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return np.nan

    idx_i, idx_j = np.triu_indices(n, k=1)
    dx = x[idx_j] - x[idx_i]
    dy = y[idx_j] - y[idx_i]

    sgnx = np.sign(dx)
    sgny = np.sign(dy)

    concordant = np.sum(sgnx * sgny > 0)
    discordant = np.sum(sgnx * sgny < 0)

    n0 = n * (n - 1) // 2
    tx = pd.Series(x).value_counts().to_numpy()
    ty = pd.Series(y).value_counts().to_numpy()
    n1 = np.sum(tx * (tx - 1) // 2)
    n2 = np.sum(ty * (ty - 1) // 2)

    denom = np.sqrt((n0 - n1) * (n0 - n2))
    if denom == 0:
        return np.nan
    return float((concordant - discordant) / denom)


def compute_x_value(
    row: dict,
    *,
    measure: str,
    k: int,
    wig_offset: int,
    rsd_trials: int,
    rsd_seed: int,
) -> float:
    """
    Compute or read X(query) for a given measure.

    Priority:
      1) If `measure` maps to a known per-query key and the key exists in the row, read it.
      2) Else if `measure` looks like a per-query key (may include '{k}'), read it.
      3) Else fall back to computing known score-based measures from the score list.
    """
    if not isinstance(measure, str) or not measure.strip():
        return np.nan
    m = measure.strip()

    # 1) Known alias -> per-query field template.
    tmpl = ALIAS_TO_FIELD_TEMPLATE.get(m)
    if tmpl is not None:
        key = tmpl.format(k=k) if "{k}" in tmpl else tmpl
        if key in row:
            try:
                v = float(row.get(key))
                if np.isfinite(v):
                    return v
            except Exception:
                pass

    # 2) Treat unknown names as per-query keys (with optional {k} placeholder).
    if ("{k}" in m) or (m in row) or ("_at_" in m):
        key = m.format(k=k) if "{k}" in m else m
        try:
            v = float(row.get(key, np.nan))
            return v if np.isfinite(v) else np.nan
        except Exception:
            return np.nan

    # 3) Fallback: compute a small set of known measures from scores.
    scores = pick_scores_vector(row)
    if scores.size == 0:
        return np.nan
    if m == "max_score":
        return float(scores[0])
    if m == "wig":
        return float(qpp.wig(scores, k=k, offset=wig_offset))
    if m == "nqc":
        return float(qpp.nqc(scores, k=k, offset=wig_offset))
    if m == "smv":
        return float(qpp.smv(scores, k=k))
    if m == "rsd":
        return float(qpp.rsd(scores, k=k, trials=rsd_trials, seed=rsd_seed))

    raise click.ClickException(
        f"Unknown measure '{measure}'. Pass a per-query field key (optionally with '{{k}}'), "
        "e.g. 'uef_nqc_at_k{k}', or one of the built-in computed measures: "
        + ", ".join(DEFAULT_MEASURES)
    )


@dataclass(frozen=True)
class CorrResult:
    measure: str
    y_key: str
    n_pairs: int
    spearman: float
    kendall_tau_b: float


def plot_scatter(x: np.ndarray, y: np.ndarray, xlabel: str, ylabel: str, out_png: str):
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.figure(figsize=(7.5, 6.0))
    plt.scatter(x, y, s=14, alpha=0.7)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


@click.command(name="qpp-corr")
@click.option("--base", required=True, type=click.Path(exists=True, dir_okay=False), help="per_query JSONL for base size")
@click.option(
    "--y-key",
    default="ndcg_at_10",
    show_default=True,
    help="Per-query key to correlate against (e.g., ndcg_at_10, recall_at_100).",
)
@click.option(
    "--k",
    type=int,
    default=100,
    show_default=True,
    help="k used by score-based QPP measures (wig/nqc/smv/rsd).",
)
@click.option(
    "--measure",
    "measures",
    multiple=True,
    type=str,
    help=(
        "Which QPP measures to use as X (repeatable). "
        "May be a built-in computed name (e.g. 'nqc', 'wig') or any per-query field key in the JSONL "
        "(supports '{k}', e.g. 'uef_nqc_at_k{k}'). Default: max_score, wig, nqc, smv, rsd."
    ),
)
@click.option(
    "--wig-offset",
    type=int,
    default=50,
    show_default=True,
    help="Offset used by WIG/NQC baseline region (passed as `offset`).",
)
@click.option(
    "--rsd-trials",
    type=int,
    default=500,
    show_default=True,
    help="Bootstrap trials for RSD.",
)
@click.option(
    "--rsd-seed",
    type=int,
    default=0,
    show_default=True,
    help="RNG seed for RSD.",
)
@click.option("--out", default="resources/diagnostics/qpp_corr", show_default=True, help="Output directory for CSV/plots")
@click.option("--plot", is_flag=True, help="Also save per-measure scatter plots")
def qpp_corr(
    base: str,
    y_key: str,
    k: int,
    measures: Tuple[str, ...],
    wig_offset: int,
    rsd_trials: int,
    rsd_seed: int,
    out: str,
    plot: bool,
):
    """
    Classical QPP: correlate X(query) with Y(query) using only the BASE per-query results file.
    """
    if k <= 0:
        raise click.BadParameter("--k must be > 0")
    if wig_offset < 0:
        raise click.BadParameter("--wig-offset must be >= 0")
    if rsd_trials <= 0:
        raise click.BadParameter("--rsd-trials must be > 0")

    base_rows = load_per_query_rows(base)
    chosen = list(measures) if measures else list(DEFAULT_MEASURES)

    os.makedirs(out, exist_ok=True)
    base_name = Path(base).stem
    out_csv = os.path.join(out, f"qpp_corr_{base_name}_y={y_key}_k={k}.csv")

    results: List[CorrResult] = []

    for mname in chosen:
        x_vals: List[float] = []
        y_vals: List[float] = []
        for row in base_rows:
            x = compute_x_value(
                row,
                measure=mname,
                k=k,
                wig_offset=wig_offset,
                rsd_trials=rsd_trials,
                rsd_seed=rsd_seed,
            )
            y = row.get(y_key, np.nan)
            try:
                y = float(y)
            except Exception:
                y = np.nan
            if np.isfinite(x) and np.isfinite(y):
                x_vals.append(float(x))
                y_vals.append(float(y))

        x_arr = np.asarray(x_vals, dtype=float)
        y_arr = np.asarray(y_vals, dtype=float)
        n_pairs = int(x_arr.size)
        rho = spearman_corr(x_arr, y_arr)
        tau = kendall_tau_b(x_arr, y_arr)
        results.append(
            CorrResult(
                measure=mname,
                y_key=y_key,
                n_pairs=n_pairs,
                spearman=rho,
                kendall_tau_b=tau,
            )
        )

        click.echo(
            f"{mname}: n_pairs={n_pairs} "
            f"spearman={rho if np.isfinite(rho) else 'nan'} "
            f"kendall_tau_b={tau if np.isfinite(tau) else 'nan'}"
        )

        if plot and n_pairs >= 3:
            safe = re.sub(r"[^A-Za-z0-9_.=-]+", "_", mname)
            out_png = os.path.join(out, f"scatter_{safe}_vs_{y_key}_{base_name}.png")
            plot_scatter(x_arr, y_arr, xlabel=mname, ylabel=y_key, out_png=out_png)

    df = pd.DataFrame(
        [
            {
                "measure": r.measure,
                "y_key": r.y_key,
                "n_pairs": r.n_pairs,
                "spearman": None if np.isnan(r.spearman) else float(r.spearman),
                "kendall_tau_b": None if np.isnan(r.kendall_tau_b) else float(r.kendall_tau_b),
            }
            for r in results
        ]
    ).sort_values(by="spearman", ascending=False, na_position="last")
    df.to_csv(out_csv, index=False)
    click.echo(f"Saved CSV: {out_csv}")


__all__ = ["qpp_corr"]
