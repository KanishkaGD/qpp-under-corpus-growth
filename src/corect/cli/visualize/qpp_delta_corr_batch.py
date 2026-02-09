#!/usr/bin/env python3
"""
Batch computation of correlations between BASE per-query measures (X) and deltas in
retrieval metrics (OTHER - BASE) across multiple corpus sizes.

This is a convenience wrapper around the existing per-query JSONL format produced
by `corect` evaluation utilities.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import click
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def load_jsonl(path: str) -> List[dict]:
    with open(path, "r") as f:
        return [json.loads(l) for l in f if l.strip()]


def find_per_query_dirs(
    results_root: str,
    model: str,
    dataset: str,
    dim: int,
    q: int,
) -> List[Path]:
    root = Path(results_root) / model / dataset
    if not root.exists():
        return []
    pat = f"**/dim={dim}/q={q}/per_query"
    return sorted([p for p in root.glob(pat) if p.is_dir()])


def parse_size_from_path(p: Path) -> int | None:
    stem = p.stem
    m = re.findall(r"(\d[\d,_]*)", stem)
    if not m:
        return None
    raw = m[-1].replace("_", "").replace(",", "")
    try:
        return int(raw)
    except ValueError:
        return None


def pick_scalar_columns(example_row: dict) -> List[str]:
    cols: List[str] = []
    for k, v in example_row.items():
        if k == "query_id":
            continue
        if isinstance(v, (list, dict)):
            continue
        cols.append(k)
    return cols


def load_per_query_df(path: str) -> pd.DataFrame:
    rows = load_jsonl(path)
    if not rows or not isinstance(rows[0], dict) or "query_id" not in rows[0]:
        raise click.ClickException(f"File '{path}' does not look like per-query JSONL (missing `query_id`).")

    scalar_cols = pick_scalar_columns(rows[0])
    df = pd.DataFrame(rows, columns=["query_id", *scalar_cols])
    df["query_id"] = df["query_id"].astype(str)
    df = df.set_index("query_id", drop=True)

    for c in scalar_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def spearman_corr_all_against(
    X: pd.DataFrame,
    y: pd.Series,
) -> Tuple[pd.Series, pd.Series]:
    """
    Spearman correlations of each column of X with y (SciPy reference implementation).
    Returns (rho, n_pairs) with index == X.columns.
    """
    y_arr = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
    rho_vals: Dict[str, float] = {}
    n_pairs: Dict[str, int] = {}

    for col in X.columns:
        x_arr = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=float)
        m = np.isfinite(x_arr) & np.isfinite(y_arr)
        n = int(np.sum(m))
        n_pairs[col] = n
        if n < 3:
            rho_vals[col] = np.nan
            continue
        x_use = x_arr[m]
        y_use = y_arr[m]
        if np.allclose(x_use, x_use[0]) or np.allclose(y_use, y_use[0]):
            rho_vals[col] = np.nan
            continue
        corr = spearmanr(x_use, y_use).correlation
        rho_vals[col] = np.nan if corr is None or np.isnan(corr) else float(corr)

    return pd.Series(rho_vals), pd.Series(n_pairs).astype(int)


def iter_other_files(per_query_dir: Path, base_name: str, glob_pat: str) -> List[Path]:
    paths = [p for p in sorted(per_query_dir.glob(glob_pat)) if p.is_file() and p.name != base_name]
    return paths


def delta_keys_from_base(base_df: pd.DataFrame, prefixes: Sequence[str], ks: Sequence[int]) -> List[str]:
    """
    Choose exact delta targets like `recall_at_10`, `ndcg_at_100` from the base schema.
    """
    keys: List[str] = []
    for p in prefixes:
        for k in ks:
            key = f"{p}_at_{int(k)}"
            if key in base_df.columns:
                keys.append(key)
    return keys


def build_top_measures_by_dataset(
    df: pd.DataFrame,
    *,
    top_n: int,
    min_pairs: int,
) -> pd.DataFrame:
    """
    Aggregate correlations across models/other sizes and keep top measures per dataset.

    Scoring:
      mean_abs_rho = mean(|spearman_rho|) over finite cells with n_pairs >= min_pairs.
      mean_rho     = mean(spearman_rho) over the same cells.
    """
    d = df.copy()
    d.loc[d["n_pairs"] < int(min_pairs), "spearman_rho"] = np.nan
    d = d[np.isfinite(d["spearman_rho"].to_numpy())]
    if d.empty:
        return pd.DataFrame(
            columns=[
                "dataset",
                "delta_key",
                "measure_key",
                "mean_abs_rho",
                "mean_rho",
                "n_cells",
            ]
        )

    g = (
        d.assign(abs_rho=lambda x: x["spearman_rho"].abs())
        .groupby(["dataset", "delta_key", "measure_key"], as_index=False)
        .agg(
            mean_abs_rho=("abs_rho", "mean"),
            mean_rho=("spearman_rho", "mean"),
            n_cells=("spearman_rho", "size"),
        )
    )
    g = g.sort_values(["dataset", "delta_key", "mean_abs_rho"], ascending=[True, True, False])
    top = g.groupby(["dataset", "delta_key"], as_index=False, sort=False).head(int(top_n))
    return top


def _html_escape(s: object) -> str:
    import html

    return html.escape("" if s is None else str(s))


def render_top_measures_html(top_df: pd.DataFrame, *, title: str) -> str:
    css = """
    :root { --bg:#0b0d10; --fg:#e8eef6; --muted:#a6b2c2; --card:#11151b; --grid:#243041; }
    html, body { background: var(--bg); color: var(--fg); font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial; }
    .wrap { max-width: 1100px; margin: 0 auto; padding: 24px; }
    .title { font-size: 20px; font-weight: 700; margin: 0 0 6px 0; }
    .sub { color: var(--muted); margin: 0 0 18px 0; font-size: 13px; }
    .card { background: var(--card); border: 1px solid var(--grid); border-radius: 10px; padding: 14px 16px; margin: 16px 0; }
    .h { font-size: 15px; font-weight: 700; margin: 0 0 10px 0; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { border: 1px solid var(--grid); padding: 7px 9px; }
    th { background: #0e1218; text-align: left; }
    td.num { text-align: right; font-variant-numeric: tabular-nums; }
    """

    def fmt(x: float) -> str:
        if x is None or not np.isfinite(x):
            return ""
        return f"{float(x):.3f}"

    cards: List[str] = []
    if top_df.empty:
        cards.append(
            '<div class="card"><div class="h">No data</div><div class="sub">No finite correlations after filtering.</div></div>'
        )
    else:
        for (dataset, delta_key), g in top_df.groupby(["dataset", "delta_key"], sort=True):
            rows = []
            for _, r in g.iterrows():
                rows.append(
                    "<tr>"
                    f"<td>{_html_escape(r['measure_key'])}</td>"
                    f"<td class='num'>{_html_escape(fmt(r['mean_abs_rho']))}</td>"
                    f"<td class='num'>{_html_escape(fmt(r['mean_rho']))}</td>"
                    f"<td class='num'>{_html_escape(int(r['n_cells']))}</td>"
                    "</tr>"
                )
            table = (
                "<table><thead><tr>"
                "<th>measure</th><th>mean |ρ|</th><th>mean ρ</th><th>cells</th>"
                "</tr></thead><tbody>"
                + "".join(rows)
                + "</tbody></table>"
            )
            cards.append(
                f"<div class='card'><div class='h'>{_html_escape(dataset)} &middot; Δ{_html_escape(delta_key)}</div>{table}</div>"
            )

    return f"""<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>{_html_escape(title)}</title>
    <style>{css}</style>
  </head>
  <body>
    <div class="wrap">
      <div class="title">{_html_escape(title)}</div>
      <div class="sub">Top measures per dataset by mean absolute Spearman correlation (aggregated across models and other sizes).</div>
      {''.join(cards)}
    </div>
  </body>
</html>
"""


def _is_unsupervised_measure(measure_key: str) -> bool:
    """
    Unsupervised == score-distribution-only measures (no qrels).
    """
    return str(measure_key).startswith(
        (
            "ws_at_k",
            "projected_risk_at_k",
            "robust_risk_at_k",
            "nqc_at_k",
            "wig_at_k",
            "sigma_k_at_k",
            "smv_at_k",
            "growth_noise_dropout_at_k",
            "rsd_at_k",
            "combined_at_k",
            "pair_ratio_at_k",
            "a_pair_ratio_at_k",
        )
    )


BASELINE_KEYS = ("avg_rel_rank_at_k10", "avg_rel_rank_at_k100")


def build_top_measures_per_pair(
    df: pd.DataFrame,
    *,
    top_n: int,
    min_pairs: int,
) -> pd.DataFrame:
    """
    Keep top unsupervised measures per (model, dataset, delta_key, other_size),
    and always include avg-relevant-rank baselines.
    """
    d = df.copy()
    d.loc[d["n_pairs"] < int(min_pairs), "spearman_rho"] = np.nan
    d = d[np.isfinite(d["spearman_rho"].to_numpy())]
    if d.empty:
        return pd.DataFrame(
            columns=[
                "model",
                "dataset",
                "delta_key",
                "base_size",
                "other_size",
                "measure_key",
                "kind",
                "rank",
                "mean_abs_rho",
                "mean_rho",
                "n_cells",
            ]
        )

    d = d[d["measure_key"].astype(str).apply(lambda k: _is_unsupervised_measure(k) or (k in BASELINE_KEYS))]
    if d.empty:
        return pd.DataFrame(
            columns=[
                "model",
                "dataset",
                "delta_key",
                "base_size",
                "other_size",
                "measure_key",
                "kind",
                "rank",
                "mean_abs_rho",
                "mean_rho",
                "n_cells",
            ]
        )

    g = (
        d.assign(abs_rho=lambda x: x["spearman_rho"].abs())
        .groupby(["model", "dataset", "delta_key", "base_size", "other_size", "measure_key"], as_index=False)
        .agg(
            mean_abs_rho=("abs_rho", "mean"),
            mean_rho=("spearman_rho", "mean"),
            n_cells=("spearman_rho", "size"),
        )
    )

    out_rows: List[Dict[str, object]] = []
    group_cols = ["model", "dataset", "delta_key", "base_size", "other_size"]
    for _, gg in g.groupby(group_cols, sort=True):
        gg = gg.copy()
        gg["is_baseline"] = gg["measure_key"].isin(BASELINE_KEYS)

        unsup = gg[~gg["is_baseline"]].sort_values("mean_abs_rho", ascending=False).head(int(top_n))
        base = gg[gg["is_baseline"]].sort_values("measure_key", ascending=True)

        if not unsup.empty:
            unsup = unsup.reset_index(drop=True)
            unsup["rank"] = (np.arange(len(unsup)) + 1).astype(int)
            unsup["kind"] = "unsupervised"
        if not base.empty:
            base = base.copy()
            base["rank"] = ""
            base["kind"] = "baseline"

        merged = pd.concat([unsup, base], axis=0, ignore_index=True)
        for _, r in merged.iterrows():
            out_rows.append(
                {
                    "model": r["model"],
                    "dataset": r["dataset"],
                    "delta_key": r["delta_key"],
                    "base_size": int(r["base_size"]),
                    "other_size": int(r["other_size"]),
                    "measure_key": r["measure_key"],
                    "kind": r["kind"],
                    "rank": r["rank"],
                    "mean_abs_rho": float(r["mean_abs_rho"]),
                    "mean_rho": float(r["mean_rho"]),
                    "n_cells": int(r["n_cells"]),
                }
            )

    return pd.DataFrame(out_rows)


def render_top_measures_per_pair_html(top_df: pd.DataFrame, *, title: str) -> str:
    css = """
    :root { --bg:#0b0d10; --fg:#e8eef6; --muted:#a6b2c2; --card:#11151b; --grid:#243041; }
    html, body { background: var(--bg); color: var(--fg); font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial; }
    .wrap { max-width: 1250px; margin: 0 auto; padding: 24px; }
    .title { font-size: 20px; font-weight: 700; margin: 0 0 6px 0; }
    .sub { color: var(--muted); margin: 0 0 18px 0; font-size: 13px; }
    .card { background: var(--card); border: 1px solid var(--grid); border-radius: 10px; padding: 14px 16px; margin: 16px 0; }
    .h { font-size: 15px; font-weight: 700; margin: 0 0 10px 0; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { border: 1px solid var(--grid); padding: 7px 9px; }
    th { background: #0e1218; text-align: left; }
    td.num { text-align: right; font-variant-numeric: tabular-nums; }
    """

    def fmt(x: float) -> str:
        if x is None or not np.isfinite(x):
            return ""
        return f"{float(x):.3f}"

    cards: List[str] = []
    if top_df.empty:
        cards.append(
            '<div class="card"><div class="h">No data</div><div class="sub">No finite correlations after filtering.</div></div>'
        )
    else:
        group_cols = ["dataset", "model", "delta_key", "base_size", "other_size"]
        for (dataset, model, delta_key, base_size, other_size), g in top_df.groupby(group_cols, sort=True):
            g = g.copy()
            g["sort_rank"] = pd.to_numeric(g["rank"], errors="coerce")
            g = g.sort_values(["kind", "sort_rank", "measure_key"], ascending=[True, True, True])

            rows = []
            for _, r in g.iterrows():
                rows.append(
                    "<tr>"
                    f"<td>{_html_escape(r['measure_key'])}</td>"
                    f"<td>{_html_escape(r['kind'])}</td>"
                    f"<td class='num'>{_html_escape(r['rank'])}</td>"
                    f"<td class='num'>{_html_escape(fmt(r['mean_abs_rho']))}</td>"
                    f"<td class='num'>{_html_escape(fmt(r['mean_rho']))}</td>"
                    f"<td class='num'>{_html_escape(int(r['n_cells']))}</td>"
                    "</tr>"
                )
            table = (
                "<table><thead><tr>"
                "<th>measure</th><th>kind</th><th>rank</th><th>mean |ρ|</th><th>mean ρ</th><th>cells</th>"
                "</tr></thead><tbody>"
                + "".join(rows)
                + "</tbody></table>"
            )
            cards.append(
                f"<div class='card'><div class='h'>{_html_escape(dataset)} / {_html_escape(model)} &middot; Δ{_html_escape(delta_key)} &middot; {int(base_size)}→{int(other_size)}</div>{table}</div>"
            )

    return f"""<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>{_html_escape(title)}</title>
    <style>{css}</style>
  </head>
  <body>
    <div class="wrap">
      <div class="title">{_html_escape(title)}</div>
      <div class="sub">Top unsupervised measures (+ avg relevant-rank baselines) per base→other pair. Scores are mean Spearman ρ aggregated across contexts.</div>
      {''.join(cards)}
    </div>
  </body>
</html>
"""


MODEL_DISPLAY = {
    "e5": "E5",
    "jina": "Jina",
    "snowflake": "Snflake",
}

MODEL_ORDER = ["e5", "jina", "snowflake"]

DATASET_DISPLAY = {
    "climate_fever_local": "CLI. FEVER",
    "passage": "CORE",
}

DATASET_ORDER = ["climate_fever_local", "passage"]

# Unsupervised predictors to include in the LaTeX tables (score-based only; no qrels).
# Note: The supervised baseline (metric@100 itself) is inserted per-table as the first row.
LATEX_UNSUP_PREDICTORS: List[Tuple[str, str]] = [
    ("nqc_at_k100", r"\textit{NQC}"),
    ("sigma_k_at_k100", r"\textit{$\sigma$}"),
    ("wig_at_k100", r"\textit{WIG}"),
    ("ws_at_k100", r"\textit{Wasserstein}"),
    ("smv_at_k100", r"\textit{SMV}"),
    ("pair_ratio_at_k100", r"\textit{pairRatio}"),
    ("a_pair_ratio_at_k100", r"\textit{A-pairRatio}"),
    ("growth_noise_dropout_at_k100", r"\textit{Dropout}"),
    ("rsd_at_k100", r"\textit{RSD}"),
]


def _latex_escape(s: object) -> str:
    # Minimal escaping for captions/labels; predictors are pre-formatted LaTeX.
    text = "" if s is None else str(s)
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("~", r"\textasciitilde{}")
        .replace("^", r"\textasciicircum{}")
    )


def _latex_label_safe(s: str) -> str:
    # Safe for \label{...}: strip/replace problematic characters; keep it compact.
    out = []
    for ch in str(s):
        if ch.isalnum():
            out.append(ch)
        elif ch in ("-", ":", "_"):
            out.append(ch)
        else:
            out.append("-")
    return "".join(out).strip("-")


def _fmt_signed4(x: float | None) -> str:
    if x is None or not np.isfinite(x):
        return "--"
    return f"{float(x):+0.4f}"


def make_unsup_latex_table(
    df: pd.DataFrame,
    *,
    datasets: Sequence[str],
    delta_key: str,
    base_size: int,
    factors: Sequence[int] = (10, 100, 1000),
) -> str:
    """
    Build a LaTeX table (booktabs) for multiple datasets + one delta_key, with columns for size multipliers.
    """
    # Insert the supervised baseline (metric itself) as the first predictor row.
    if delta_key == "recall_at_100":
        baseline = ("recall_at_100", r"\textit{Recall@100}")
    elif delta_key == "ndcg_at_100":
        baseline = ("ndcg_at_100", r"\textit{NDCG@100}")
    else:
        return ""

    predictors: List[Tuple[str, str]] = [baseline, *LATEX_UNSUP_PREDICTORS]
    allowed_measures = [k for k, _ in predictors]
    d = df[
        (df["dataset"].isin(list(datasets)))
        & (df["delta_key"] == delta_key)
        & (df["measure_key"].isin(allowed_measures))
    ].copy()
    if d.empty:
        return ""

    d = d[d["base_size"] == int(base_size)].copy()
    if d.empty:
        return ""

    d["other_size"] = pd.to_numeric(d["other_size"], errors="coerce")
    d = d.dropna(subset=["other_size"])
    d["other_size"] = d["other_size"].astype(int)

    d["factor"] = d["other_size"] / float(base_size)
    d = d[np.isfinite(d["factor"].to_numpy())]
    d = d[d["factor"].round().astype(int).isin(list(factors))]
    d["factor"] = d["factor"].round().astype(int)
    d = d[d["other_size"] > int(base_size)]
    if d.empty:
        return ""

    # Aggregate across contexts by mean rho.
    agg = (
        d.groupby(["dataset", "model", "measure_key", "factor"], as_index=False)["spearman_rho"]
        .mean()
        .rename(columns={"spearman_rho": "rho"})
    )

    # Determine best (max abs) predictor per (dataset, model, factor) for bolding.
    best: set[tuple[str, str, int, str]] = set()
    for (ds, m, f), gg in agg.groupby(["dataset", "model", "factor"], sort=False):
        gg = gg[np.isfinite(gg["rho"].to_numpy())]
        if gg.empty:
            continue
        idx = (gg["rho"].abs()).idxmax()
        best.add((str(ds), str(m), int(f), str(gg.loc[idx, "measure_key"])))

    header_cols = " & ".join([rf"\textbf{{ $\times${int(f)}}}" for f in factors])
    lines: List[str] = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\setlength{\tabcolsep}{6pt}")
    lines.append(
        rf"\caption{{Unsupervised predictors vs $\Delta$ { _latex_escape(delta_key.replace('_at_', '@')) } (base={base_size}).}}"
    )
    ds_part = "-".join([DATASET_DISPLAY.get(x, x) for x in datasets])
    label_safe = _latex_label_safe(f"tab:predictors-vs-delta-{ds_part}-{delta_key}-base{base_size}")
    lines.append(rf"\label{{{label_safe}}}")
    lines.append(r"\begin{tabular}{l l l " + " ".join(["r"] * len(factors)) + r"}")
    lines.append(r"\toprule")
    lines.append(rf"\textbf{{Dataset}} & \textbf{{Model}} & \textbf{{Predictor}} & {header_cols} \\")
    lines.append(r"\midrule")

    dataset_order = [d for d in DATASET_ORDER if d in set(datasets)] + [d for d in datasets if d not in set(DATASET_ORDER)]
    for di, dataset in enumerate(dataset_order):
        ds_name = DATASET_DISPLAY.get(dataset, dataset)
        for mi, model in enumerate(MODEL_ORDER):
            sub = agg[(agg["dataset"] == dataset) & (agg["model"] == model)]
            if sub.empty:
                continue
            model_name = MODEL_DISPLAY.get(model, model)

            lookup: Dict[tuple[str, int], float] = {}
            for _, r in sub.iterrows():
                lookup[(str(r["measure_key"]), int(r["factor"]))] = float(r["rho"]) if np.isfinite(r["rho"]) else np.nan

            for measure_key, display in predictors:
                vals = []
                for f in factors:
                    v = lookup.get((measure_key, int(f)), np.nan)
                    cell = _fmt_signed4(v)
                    if (dataset, model, int(f), measure_key) in best and cell != "--":
                        cell = rf"\textbf{{{cell}}}"
                    vals.append(cell)
                lines.append(
                    rf"{_latex_escape(ds_name)} & {_latex_escape(model_name)} & {display} & " + " & ".join(vals) + r" \\"
                )

            # Model separator (within dataset).
            if mi != len(MODEL_ORDER) - 1:
                lines.append(r"\midrule")

        # Dataset separator.
        if di != len(dataset_order) - 1:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


@click.command(name="qpp-delta-corr-latex")
@click.option(
    "--csv",
    "csv_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="CSV from `qpp-delta-corr-batch` (all measures).",
)
@click.option("--base-size", type=int, default=10000, show_default=True, help="Base corpus size used in the CSV.")
@click.option(
    "--datasets",
    default="",
    show_default=True,
    help="Comma-separated dataset names to include (empty = all found in CSV).",
)
@click.option(
    "--out",
    default="resources/diagnostics/qpp_delta_corr_batch",
    show_default=True,
    help="Output directory for .tex files.",
)
def qpp_delta_corr_latex(csv_path: str, base_size: int, datasets: str, out: str):
    """
    Generate LaTeX tables (booktabs) for recall@100 and ndcg@100 using only unsupervised measures.
    """
    if base_size <= 0:
        raise click.BadParameter("--base-size must be > 0")

    df = pd.read_csv(csv_path)
    required = {"model", "dataset", "delta_key", "base_size", "other_size", "measure_key", "spearman_rho"}
    missing = required - set(df.columns)
    if missing:
        raise click.ClickException(f"Missing required columns in CSV: {sorted(missing)}")

    # Filter target delta keys.
    wanted_delta = {"recall_at_100", "ndcg_at_100"}
    df = df[df["delta_key"].isin(wanted_delta)].copy()
    if df.empty:
        raise click.ClickException(f"No rows for delta keys {sorted(wanted_delta)} in '{csv_path}'.")

    dataset_list = [d.strip() for d in str(datasets).split(",") if d.strip()]
    if dataset_list:
        df = df[df["dataset"].isin(dataset_list)].copy()
    if df.empty:
        raise click.ClickException("No rows left after dataset filtering.")

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_list = dataset_list if dataset_list else sorted(df["dataset"].unique())
    parts: List[str] = []
    for dk in ["recall_at_100", "ndcg_at_100"]:
        tbl = make_unsup_latex_table(df, datasets=ds_list, delta_key=dk, base_size=base_size)
        if tbl:
            parts.append(tbl)
    if not parts:
        raise click.ClickException("No LaTeX tables generated (missing required sizes or measures).")

    out_path = out_dir / f"qpp_delta_corr_unsup_base{base_size}.tex"
    out_path.write_text("\n".join(parts), encoding="utf-8")
    click.echo(f"Wrote: {out_path}")

@click.command(name="qpp-delta-corr-batch")
@click.option("--results-root", default="results", show_default=True, help="Root directory containing results/<model>/...")
@click.option("--models", default="e5,jina,snowflake", show_default=True, help="Comma-separated model names.")
@click.option(
    "--datasets",
    default="passage,climate_fever_local",
    show_default=True,
    help="Comma-separated dataset roots under each model directory.",
)
@click.option("--dim", type=int, default=1024, show_default=True, help="Embedding dimensionality to match in path.")
@click.option("--q", type=int, default=32, show_default=True, help="Quantization bits (q=32) to match in path.")
@click.option("--base-size", type=int, default=10000, show_default=True, help="Corpus size to use as base.")
@click.option("--glob", "glob_pat", default="*.jsonl", show_default=True, help="Which per_query files to include.")
@click.option(
    "--delta-prefix",
    "delta_prefixes",
    multiple=True,
    default=("recall", "ndcg"),
    show_default=True,
    help="Repeatable prefixes (e.g., recall, ndcg) to build delta targets like recall_at_100.",
)
@click.option(
    "--delta-ks",
    default="10,100",
    show_default=True,
    help="Comma-separated k values to use for delta targets (e.g., '10,100').",
)
@click.option(
    "--out",
    default="resources/diagnostics/qpp_delta_corr_batch",
    show_default=True,
    help="Output directory for CSV summaries.",
)
@click.option(
    "--summary-top-n",
    type=int,
    default=10,
    show_default=True,
    help="Top unsupervised measures per (model,dataset,delta,other_size) pair (0 to disable).",
)
@click.option("--summary-min-pairs", type=int, default=10, show_default=True, help="Min pairs per cell for summary.")
def qpp_delta_corr_batch(
    results_root: str,
    models: str,
    datasets: str,
    dim: int,
    q: int,
    base_size: int,
    glob_pat: str,
    delta_prefixes: Tuple[str, ...],
    delta_ks: str,
    out: str,
    summary_top_n: int,
    summary_min_pairs: int,
):
    """
    For each (model, dataset) matching per_query directories, correlate every scalar
    per-query measure in the BASE file against Δ(recall/ndcg) between BASE and each OTHER size.
    """
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    dataset_list = [d.strip() for d in datasets.split(",") if d.strip()]
    if not model_list:
        raise click.BadParameter("--models must contain at least one entry.")
    if not dataset_list:
        raise click.BadParameter("--datasets must contain at least one entry.")
    if base_size <= 0:
        raise click.BadParameter("--base-size must be > 0")
    if summary_top_n < 0:
        raise click.BadParameter("--summary-top-n must be >= 0")
    if summary_min_pairs <= 0:
        raise click.BadParameter("--summary-min-pairs must be > 0")
    try:
        ks = [int(x.strip()) for x in str(delta_ks).split(",") if x.strip()]
    except ValueError as e:
        raise click.BadParameter(f"Invalid --delta-ks value: {delta_ks}") from e
    if not ks:
        raise click.BadParameter("--delta-ks must contain at least one integer k.")

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, object]] = []

    for model in model_list:
        for dataset in dataset_list:
            per_query_dirs = find_per_query_dirs(results_root, model, dataset, dim=dim, q=q)
            if not per_query_dirs:
                click.echo(f"[skip] no per_query dirs found for {model}/{dataset} dim={dim} q={q}")
                continue

            for per_query_dir in per_query_dirs:
                base_path = per_query_dir / f"{base_size}.jsonl"
                if not base_path.exists():
                    click.echo(f"[skip] base not found: {base_path}")
                    continue

                base_df = load_per_query_df(str(base_path))
                if base_df.empty:
                    click.echo(f"[skip] empty base: {base_path}")
                    continue

                delta_keys = delta_keys_from_base(base_df, prefixes=delta_prefixes, ks=ks)
                if not delta_keys:
                    click.echo(f"[skip] no delta keys (prefixes={list(delta_prefixes)}): {base_path}")
                    continue

                other_paths = iter_other_files(per_query_dir, base_name=base_path.name, glob_pat=glob_pat)
                if not other_paths:
                    click.echo(f"[skip] no other files matched under: {per_query_dir}")
                    continue

                # All scalar measures in base (exclude score lists by construction).
                measure_cols = [c for c in base_df.columns if c != "query_id"]
                X_all = base_df[measure_cols]

                for other_path in other_paths:
                    other_df = load_per_query_df(str(other_path))
                    shared = base_df.index.intersection(other_df.index)
                    if shared.size < 3:
                        continue

                    b = base_df.loc[shared]
                    o = other_df.loc[shared]
                    # Restrict to delta keys that exist in both frames (robust to schema drift).
                    dk = [k for k in delta_keys if k in b.columns and k in o.columns]
                    if not dk:
                        continue

                    deltas = o[dk] - b[dk]
                    X = X_all.loc[shared]

                    other_size = parse_size_from_path(other_path)
                    if other_size is not None and other_size <= int(base_size):
                        continue
                    context = str(per_query_dir.relative_to(Path(results_root))) if Path(results_root) in per_query_dir.parents else str(per_query_dir)

                    for dkey in dk:
                        rho, n_pairs = spearman_corr_all_against(X, deltas[dkey])
                        for mkey in rho.index:
                            all_rows.append(
                                {
                                    "model": model,
                                    "dataset": dataset,
                                    "context": context,
                                    "base_size": int(base_size),
                                    "other_size": other_size,
                                    "base_path": str(base_path),
                                    "other_path": str(other_path),
                                    "delta_key": dkey,
                                    "measure_key": mkey,
                                    "n_pairs": int(n_pairs.get(mkey, 0)),
                                    "spearman_rho": float(rho.get(mkey)) if pd.notna(rho.get(mkey)) else np.nan,
                                }
                            )

    if not all_rows:
        raise click.ClickException("No correlations computed (no matching runs or insufficient shared queries).")

    df = pd.DataFrame(all_rows)
    out_csv = out_dir / f"qpp_delta_corr_all_measures_dim{dim}_q{q}_base{base_size}.csv"
    df.to_csv(out_csv, index=False)
    click.echo(f"Wrote: {out_csv}  (rows={len(df)})")

    if summary_top_n > 0:
        top = build_top_measures_per_pair(df, top_n=summary_top_n, min_pairs=summary_min_pairs)
        out_top_csv = out_dir / f"qpp_delta_corr_top{summary_top_n}_unsup_per_pair_dim{dim}_q{q}_base{base_size}.csv"
        top.to_csv(out_top_csv, index=False)

        out_top_html = out_dir / f"qpp_delta_corr_top{summary_top_n}_unsup_per_pair_dim{dim}_q{q}_base{base_size}.html"
        out_top_html.write_text(
            render_top_measures_per_pair_html(
                top,
                title=f"Top {summary_top_n} unsupervised QPP measures per pair (dim={dim}, q={q}, base={base_size})",
            ),
            encoding="utf-8",
        )
        click.echo(f"Wrote: {out_top_csv}")
        click.echo(f"Wrote: {out_top_html}")


__all__ = ["qpp_delta_corr_batch", "qpp_delta_corr_latex"]
