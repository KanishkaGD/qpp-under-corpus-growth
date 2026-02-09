#!/usr/bin/env python3
"""
Compute how well a QPP metric (computed on the BASE run) correlates with
the change in a retrieval metric (OTHER - BASE) across multiple corpus sizes.

Example:
  corect visualize qpp-delta-corr \
      --metric nqc \
      --base results/jina/passage/dim=1024/q=32/per_query/10000.jsonl \
      --other-dir results/jina/passage/dim=1024/q=32/per_query \
      --glob '*.jsonl' \
      --k 100 \
      --delta-metric recall \
      --out resources/diagnostics/qpp_delta_corr

To use an arbitrary per-query field from the BASE file as X:
  corect visualize qpp-delta-corr \
      --x-key first_relevant_rank \
      --base .../per_query/10000.jsonl \
      --other-dir .../per_query \
      --k 100 \
      --delta-metric recall
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# NOTE: We intentionally do NOT recompute QPP metrics here.
# We read the already-computed per-query metric values from the BASE JSONL.
#
# Metric name (CLI) -> per-query field template in the JSONL rows.
# Use "{k}" for keys that are parameterized by k.
METRIC_TO_BASE_FIELD_TEMPLATE: Dict[str, str] = {
    "integral_evt_safety": "projected_risk_at_k{k}",
    "robust_integral_safety": "robust_risk_at_k{k}",
    "w1_at_k": "ws_at_k{k}",
    "nqc": "nqc_at_k{k}",
    "wig": "wig_at_k{k}",
    "sigma_k": "sigma_k_at_k{k}",
    "growth_noise_dropout": "growth_noise_dropout_at_k{k}",
    "early_recall": "recall_at_10",
}


def load_jsonl(path: str) -> List[dict]:
    with open(path, "r") as f:
        return [json.loads(l) for l in f if l.strip()]

def load_per_query_rows(path: str) -> List[dict]:
    """
    Load a per-query results file.

    Expected format: JSONL where each line is a dict containing at least `query_id`
    and metric keys like `recall_at_100`, plus a scores list like `scores_top9000`.

    If a file looks like an aggregate JSON (e.g. `ndcg_at_10`, `recall_at_100`, ...),
    raise a helpful error.
    """
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        rows = load_jsonl(str(p))
    elif p.suffix.lower() == ".json":
        with open(p, "r") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            rows = obj
        else:
            # Common case: aggregate metrics JSON (no per-query rows).
            if isinstance(obj, dict) and "query_id" not in obj:
                sample_keys = sorted(list(obj.keys()))[:12]
                raise click.ClickException(
                    f"File '{path}' looks like an aggregate results JSON (keys like {sample_keys}). "
                    "This command requires per-query JSONL files (one row per query with `query_id`). "
                    "Point to files under a `per_query/` folder, e.g. `.../per_query/10000.jsonl`."
                )
            rows = [obj] if isinstance(obj, dict) else []
    else:
        raise click.ClickException(
            f"Unsupported file extension for '{path}'. Expected a per-query `.jsonl` file."
        )

    if not rows:
        raise click.ClickException(f"No rows loaded from '{path}'.")
    if not isinstance(rows[0], dict) or "query_id" not in rows[0]:
        raise click.ClickException(
            f"File '{path}' does not look like per-query JSONL (missing `query_id` in first row)."
        )
    return rows


def pick_scores_vector(row: dict) -> np.ndarray:
    """
    Find a score-list field in a per-query row. Prefer keys that look like scores,
    and otherwise use the longest numeric list.
    """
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


def parse_value(val: str) -> Any:
    val = val.strip()
    for cast in (int, float):
        try:
            return cast(val)
        except ValueError:
            continue
    return val


def parse_fixed_kwargs(kw_args: Iterable[str]) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {}
    for raw in kw_args:
        if "=" not in raw:
            raise click.BadParameter(f"Invalid --kw '{raw}'. Expected key=value")
        key, val_str = raw.split("=", 1)
        kwargs[key.strip()] = parse_value(val_str)
    return kwargs


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 3:
        return np.nan
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return np.nan
    corr = spearmanr(x, y).correlation
    return np.nan if corr is None or np.isnan(corr) else float(corr)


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


def extract_corpus_size(path: str) -> Optional[int]:
    """
    Best-effort extraction of a corpus size from a filename, e.g. '10000.jsonl' or '10_000.jsonl'.
    Uses the last digit-group found.
    """
    stem = Path(path).stem
    matches = re.findall(r"(\d[\d,_]*)", stem)
    if not matches:
        return None
    raw = matches[-1].replace("_", "").replace(",", "")
    try:
        return int(raw)
    except ValueError:
        return None


def resolve_other_paths(others: Tuple[str, ...], other_dir: Optional[str], glob_pat: str) -> List[str]:
    paths: List[str] = [str(Path(p)) for p in others]
    if other_dir:
        d = Path(other_dir)
        if not d.exists() or not d.is_dir():
            raise click.BadParameter(f"--other-dir must be an existing directory; got: {other_dir}")
        matched = [str(p) for p in sorted(d.glob(glob_pat)) if p.is_file()]
        if not matched:
            # Give a more actionable error when users accidentally point at aggregate JSON folders.
            sample = [p.name for p in sorted(d.iterdir())[:8]]
            raise click.BadParameter(
                f"No files matched --glob '{glob_pat}' under --other-dir '{other_dir}'. "
                f"Sample entries: {sample}. "
                "This command expects per-query JSONL files (typically under a `per_query/` directory)."
            )
        paths.extend(matched)
    # De-dupe while preserving order
    seen = set()
    deduped = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            deduped.append(p)
    return deduped


@dataclass(frozen=True)
class CorrRow:
    other_path: str
    other_label: str
    corpus_size: Optional[int]
    n_shared: int
    n_pairs: int
    spearman: float
    kendall_tau_b: float


def compute_qpp_vector(
    base_rows: List[dict],
    k: int,
    *,
    metric_name: str | None,
    x_key: str | None,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Returns:
      qpp_by_qid: qid -> QPP metric value (float)
      base_metric_by_qid: qid -> base retrieval metric value for rkey (filled later)
    """
    bmap = {r.get("query_id"): r for r in base_rows if r.get("query_id")}
    qpp_by_qid: Dict[str, float] = {}
    if x_key:
        key_template = x_key
    else:
        assert metric_name is not None
        key_template = METRIC_TO_BASE_FIELD_TEMPLATE.get(metric_name)
        if not key_template:
            raise click.ClickException(f"Unsupported metric '{metric_name}'")

    key = key_template.format(k=k) if "{k}" in key_template else key_template
    for qid, row in bmap.items():
        val = row.get(key, np.nan)
        try:
            val_f = float(val)
        except Exception:
            continue
        if np.isfinite(val_f):
            qpp_by_qid[qid] = val_f
    return qpp_by_qid, {qid: np.nan for qid in bmap.keys()}


def compute_corr_for_other(
    base_rows: List[dict],
    other_rows: List[dict],
    qpp_by_qid: Dict[str, float],
    rkey: str,
    min_pairs: int,
) -> Tuple[int, int, float, float]:
    b = {r.get("query_id"): r for r in base_rows if r.get("query_id")}
    o = {r.get("query_id"): r for r in other_rows if r.get("query_id")}
    shared = sorted(set(b) & set(o) & set(qpp_by_qid))
    if not shared:
        return 0, 0, np.nan, np.nan

    qpp_vals = np.array([qpp_by_qid[q] for q in shared], float)
    base_metric = np.array([b[q].get(rkey, np.nan) for q in shared], float)
    other_metric = np.array([o[q].get(rkey, np.nan) for q in shared], float)
    delta = other_metric - base_metric

    m = np.isfinite(qpp_vals) & np.isfinite(delta)
    n_pairs = int(m.sum())
    if n_pairs < max(3, min_pairs):
        return len(shared), n_pairs, np.nan, np.nan

    qpp_use = qpp_vals[m]
    delta_use = delta[m]
    return len(shared), n_pairs, spearman_corr(qpp_use, delta_use), kendall_tau_b(qpp_use, delta_use)


def plot_correlations(rows: List[CorrRow], out_png: str, title: str, xscale: str):
    os.makedirs(os.path.dirname(out_png), exist_ok=True)

    sizes = [r.corpus_size for r in rows]
    have_sizes = all(s is not None for s in sizes)
    x = np.array([s if s is not None else i for i, s in enumerate(sizes)], float)

    spearman = np.array([r.spearman for r in rows], float)
    tau = np.array([r.kendall_tau_b for r in rows], float)

    plt.figure(figsize=(9.0, 4.8))
    if np.any(np.isfinite(spearman)):
        plt.plot(x, spearman, marker="o", linewidth=2, label="Spearman ρ")
    if np.any(np.isfinite(tau)):
        plt.plot(x, tau, marker="s", linewidth=2, label="Kendall τ_b")

    plt.axhline(0, linestyle="--", linewidth=1, color="gray")
    plt.title(title)
    plt.ylabel("Correlation (QPP vs ΔMetric@k)")

    if have_sizes:
        plt.xlabel("Corpus size")
        if xscale == "log":
            plt.xscale("log")
        plt.xticks(x, [f"{int(v):,}" for v in x], rotation=30)
    else:
        plt.xlabel("Other run index (corpus size not parsed)")
        plt.xticks(x, [str(i) for i in range(len(rows))])

    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


@click.command(name="qpp-delta-corr")
@click.option(
    "--metric",
    "metric_name",
    required=False,
    type=click.Choice(sorted(METRIC_TO_BASE_FIELD_TEMPLATE.keys())),
    help="Named metric read from base per-query JSONL (not recomputed). Ignored if --x-key is set.",
)
@click.option(
    "--x-key",
    required=False,
    help=(
        "Use an arbitrary per-query field from the BASE JSONL as X (not recomputed). "
        "May include '{k}' placeholder, e.g. 'nqc_at_k{k}' or 'recall_at_{k}'."
    ),
)
@click.option("--base", required=True, type=click.Path(exists=True, dir_okay=False), help="per_query JSONL for base size")
@click.option("--other", "others", multiple=True, type=click.Path(exists=True, dir_okay=False), help="per_query JSONL for a larger/other size (repeatable)")
@click.option("--other-dir", type=click.Path(exists=True, file_okay=False), help="Directory containing per_query JSONL files")
@click.option("--glob", "glob_pat", default="*.jsonl", show_default=True, help="Glob used with --other-dir")
@click.option("--k", type=int, default=100, show_default=True, help="k for both delta metric and QPP metric")
@click.option("--delta-metric", default="recall", show_default=True, help="Base metric name used for delta (e.g., recall, ndcg, precision)")
@click.option("--kw", "kws", multiple=True, help="Fixed kwargs passed to the QPP metric (name=value)")
@click.option(
    "--corr",
    type=click.Choice(["spearman", "kendall", "both"]),
    default="both",
    show_default=True,
    help="Which correlation(s) to compute and report",
)
@click.option("--min-pairs", type=int, default=10, show_default=True, help="Minimum paired points needed to compute correlation")
@click.option("--xscale", type=click.Choice(["log", "linear"]), default="log", show_default=True, help="X-axis scale when corpus sizes are parsed")
@click.option("--out", default="resources/diagnostics/qpp_delta_corr", show_default=True, help="Output directory for plot/CSV")
@click.option("--title", help="Optional plot title override")
@click.option("--quiet", is_flag=True, help="Suppress per-file console output")
def qpp_delta_corr(
    metric_name: Optional[str],
    x_key: Optional[str],
    base: str,
    others: Tuple[str, ...],
    other_dir: Optional[str],
    glob_pat: str,
    k: int,
    delta_metric: str,
    kws: Tuple[str, ...],
    corr: str,
    min_pairs: int,
    xscale: str,
    out: str,
    title: Optional[str],
    quiet: bool,
):
    """
    Correlate a QPP metric (read from BASE per-query fields) with Δ<delta_metric>@k across many OTHER runs.

    Δ is computed per query as: other[metric_at_k] - base[metric_at_k].
    """
    if k <= 0:
        raise click.BadParameter("--k must be > 0")
    if min_pairs < 2:
        raise click.BadParameter("--min-pairs must be >= 2")
    if not x_key and not metric_name:
        raise click.BadParameter("Provide either --x-key or --metric.")

    other_paths = resolve_other_paths(others, other_dir, glob_pat)
    if not other_paths:
        raise click.BadParameter("Provide at least one --other or an --other-dir with matching files.")

    base_path = str(Path(base))
    other_paths = [p for p in other_paths if str(Path(p)) != base_path]
    if not other_paths:
        raise click.BadParameter("No OTHER files remain after removing the BASE path.")

    if kws:
        click.echo("Warning: --kw is ignored (this command no longer recomputes the QPP metric).", err=True)

    base_rows = load_per_query_rows(base_path)
    qpp_by_qid, _ = compute_qpp_vector(
        base_rows,
        k,
        metric_name=metric_name,
        x_key=x_key,
    )
    if not qpp_by_qid:
        if x_key:
            key_template = x_key
        else:
            key_template = METRIC_TO_BASE_FIELD_TEMPLATE[metric_name]
        key = key_template.format(k=k) if "{k}" in key_template else key_template
        raise click.ClickException(f"No finite X values found in base file for key '{key}'.")

    rkey = f"{delta_metric}_at_{k}"
    rows: List[CorrRow] = []

    for p in other_paths:
        other_rows = load_per_query_rows(p)
        n_shared, n_pairs, rho, tau = compute_corr_for_other(
            base_rows=base_rows,
            other_rows=other_rows,
            qpp_by_qid=qpp_by_qid,
            rkey=rkey,
            min_pairs=min_pairs,
        )
        label = Path(p).stem
        size = extract_corpus_size(p)
        row = CorrRow(
            other_path=p,
            other_label=label,
            corpus_size=size,
            n_shared=n_shared,
            n_pairs=n_pairs,
            spearman=rho,
            kendall_tau_b=tau,
        )
        rows.append(row)
        if not quiet:
            click.echo(
                f"{label}: n_shared={n_shared} n_pairs={n_pairs} "
                f"rho={row.spearman if np.isfinite(row.spearman) else 'nan'} "
                f"tau_b={row.kendall_tau_b if np.isfinite(row.kendall_tau_b) else 'nan'}"
            )

    # Sort by parsed corpus size when possible.
    if all(r.corpus_size is not None for r in rows):
        rows.sort(key=lambda r: int(r.corpus_size))  # type: ignore[arg-type]

    os.makedirs(out, exist_ok=True)
    base_name = Path(base_path).stem
    if x_key:
        x_label = x_key.format(k=k) if "{k}" in x_key else x_key
    else:
        x_label = METRIC_TO_BASE_FIELD_TEMPLATE[metric_name].format(k=k)

    safe_x = re.sub(r"[^A-Za-z0-9_.=-]+", "_", x_label)
    out_csv = os.path.join(out, f"corr_{safe_x}_vs_delta_{delta_metric}_k{k}_{base_name}.csv")
    out_png = os.path.join(out, f"corr_{safe_x}_vs_delta_{delta_metric}_k{k}_{base_name}.png")

    df = pd.DataFrame(
        [
            {
                "other_label": r.other_label,
                "other_path": r.other_path,
                "corpus_size": r.corpus_size,
                "n_shared": r.n_shared,
                "n_pairs": r.n_pairs,
                "spearman": None if np.isnan(r.spearman) else float(r.spearman),
                "kendall_tau_b": None if np.isnan(r.kendall_tau_b) else float(r.kendall_tau_b),
            }
            for r in rows
        ]
    )
    if corr == "spearman":
        df = df.drop(columns=["kendall_tau_b"])
    elif corr == "kendall":
        df = df.drop(columns=["spearman"])
    df.to_csv(out_csv, index=False)

    plot_title = title or f"{x_label} vs Δ{delta_metric}@{k}  [base={base_name}]"
    plot_correlations(rows, out_png, plot_title, xscale=xscale)

    click.echo(f"\nSaved CSV: {out_csv}")
    click.echo(f"Saved plot: {out_png}")


__all__ = ["qpp_delta_corr"]
