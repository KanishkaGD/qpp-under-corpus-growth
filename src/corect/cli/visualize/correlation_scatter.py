# Scatter plot of measure vs ΔMetric@k for two per-query JSONL runs.
import json
from typing import Callable, Tuple

import click
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_jsonl(path: str):
    with open(path, "r") as f:
        return [json.loads(l) for l in f if l.strip()]


def spearman_corr(x, y):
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


def kendall_tau_b(x, y):
    """
    Kendall's tau-b (tie-adjusted). Pure NumPy implementation (no SciPy).
    Returns np.nan for degenerate cases.
    """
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
    return (concordant - discordant) / denom


def finite_stats(name: str, arr: np.ndarray, formatter: Callable[[float], str] = lambda v: f"{v:.4f}"):
    finite_mask = np.isfinite(arr)
    cnt = int(finite_mask.sum())
    if cnt == 0:
        return f"{name}: no finite values"
    vals = arr[finite_mask]
    return (
        f"{name}: n={cnt} "
        f"mean={formatter(np.mean(vals))} "
        f"std={formatter(np.std(vals))} "
        f"min={formatter(np.min(vals))} "
        f"max={formatter(np.max(vals))}"
    )


def compute_scatter(
    base: str,
    other: str,
    measure: str,
    metric: str,
    k: int,
    out: str,
    corr: str,
    title: str | None,
    jitter: float,
    quiet: bool,
) -> Tuple[int, int]:
    base_rows = load_jsonl(base)
    other_rows = load_jsonl(other)

    b = {r["query_id"]: r for r in base_rows}
    o = {r["query_id"]: r for r in other_rows}
    shared = sorted(set(b) & set(o))
    if not shared:
        raise click.ClickException("No shared query_id values between base and other inputs.")

    meas = np.array([b[q].get(measure, np.nan) for q in shared], float)
    rkey = f"{metric}_at_{k}"
    base_metric = np.array([b[q].get(rkey, np.nan) for q in shared], float)
    other_metric = np.array([o[q].get(rkey, np.nan) for q in shared], float)
    delta = other_metric - base_metric

    m = np.isfinite(meas) & np.isfinite(delta)
    n = int(m.sum())
    dropped = len(shared) - n

    def log(msg: str):
        if not quiet:
            click.echo(msg)

    log(f"Calculating delta for key '{rkey}' across {len(shared)} shared queries")
    log(finite_stats("measure", meas))
    log(finite_stats("base_metric", base_metric))
    log(finite_stats("other_metric", other_metric))
    log(finite_stats("delta", delta))

    if n < 3:
        raise click.ClickException(f"Need at least 3 finite paired points for plotting/correlation; got {n}.")

    meas_plot = meas[m]
    delta_plot = delta[m]
    if jitter > 0:
        meas_plot = meas_plot + np.random.normal(scale=jitter, size=meas_plot.shape)
        delta_plot = delta_plot + np.random.normal(scale=jitter, size=delta_plot.shape)

    corr_parts = []
    if corr in ("spearman", "both"):
        corr_parts.append(("ρ", spearman_corr(meas_plot, delta_plot)))
    if corr in ("kendall", "both"):
        corr_parts.append(("τ_b", kendall_tau_b(meas_plot, delta_plot)))

    corr_text = ", ".join(f"{label}={val:+.3f}" for label, val in corr_parts if np.isfinite(val))

    plt.figure(figsize=(7.5, 6))
    pos_mask = delta_plot >= 0
    neg_mask = ~pos_mask
    if np.any(pos_mask):
        plt.scatter(meas_plot[pos_mask], delta_plot[pos_mask], s=14, alpha=0.7, color="tab:blue", label="Δ ≥ 0")
    if np.any(neg_mask):
        plt.scatter(meas_plot[neg_mask], delta_plot[neg_mask], s=14, alpha=0.7, color="tab:orange", label="Δ < 0")

    plt.axhline(0, linestyle="--", linewidth=1, color="gray", label="Δ=0")

    plt.xlabel(measure + " (from base)")
    plt.ylabel(f"Δ{metric.capitalize()}@{k}")
    default_title = f"Scatter (n={n}"
    if corr_text:
        default_title += f", {corr_text}"
    default_title += ")"
    if dropped:
        default_title += f"  [{dropped} dropped]"
    plt.title(title or default_title)

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=160)
    plt.close()
    log(f"Plot saved to {out}")
    return n, dropped


@click.command(name="scatter-plot")
@click.option("--base", required=True, type=click.Path(exists=True, dir_okay=False), help="per_query JSONL for base size")
@click.option("--other", required=True, type=click.Path(exists=True, dir_okay=False), help="per_query JSONL for comparison size")
@click.option("--measure", required=True, help="measure key taken from BASE")
@click.option("--metric", default="recall", show_default=True, help="metric name (e.g. recall, ndcg, precision)")
@click.option("--k", type=int, required=True, help="k for metric_at_k (must be > 0)")
@click.option("--out", default="scatter.png", show_default=True, help="output PNG path")
@click.option(
    "--corr",
    type=click.Choice(["spearman", "kendall", "both"]),
    default="spearman",
    show_default=True,
    help="Correlation to report between measure and ΔMetric@k",
)
@click.option("--title", help="Optional plot title override")
@click.option(
    "--jitter",
    type=float,
    default=0.0,
    show_default=True,
    help="Gaussian jitter std-dev added to both axes to reduce overplotting",
)
@click.option("--quiet", is_flag=True, help="Suppress verbose console output")
def scatter_plot(base, other, measure, metric, k, out, corr, title, jitter, quiet):
    """
    Scatter: measure (from base) vs ΔMetric@k (other - base).
    """
    if k <= 0:
        raise click.BadParameter("--k must be > 0")
    if jitter < 0:
        raise click.BadParameter("--jitter must be non-negative")

    compute_scatter(
        base=base,
        other=other,
        measure=measure,
        metric=metric,
        k=k,
        out=out,
        corr=corr,
        title=title,
        jitter=jitter,
        quiet=quiet,
    )
