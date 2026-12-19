"""Observable-space evaluation metrics, group-clustered bootstrap CIs, and multi-seed aggregation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _safe_pearson_1d(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    den = float(np.sqrt(np.sum(ac * ac) * np.sum(bc * bc)))
    if den < eps:
        return 0.0
    return float(np.sum(ac * bc) / den)


def _safe_spearman_1d(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    val = spearmanr(a, b).statistic
    if val is None or np.isnan(val):
        return 0.0
    return float(val)


def _safe_r2_1d(pred: np.ndarray, true: np.ndarray, eps: float = 1e-12) -> float:
    ss_res = float(np.sum((true - pred) ** 2))
    tc = true - true.mean()
    ss_tot = float(np.sum(tc * tc))
    if ss_tot < eps:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def _compute_retrieval_metrics(
    delta_pred: np.ndarray,
    delta_true: np.ndarray,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Cosine retrieval of matching mean-centered delta profiles across test perturbations."""
    n = delta_pred.shape[0]
    if n < 2:
        return {"retrieval_top1": 1.0, "retrieval_top5": 1.0, "retrieval_mrr": 1.0}

    p = delta_pred - delta_pred.mean(axis=0, keepdims=True)
    t = delta_true - delta_true.mean(axis=0, keepdims=True)
    p_norm = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), eps)
    t_norm = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), eps)
    sim = p_norm @ t_norm.T  # (N, N)

    ranks: list[int] = []
    for i in range(n):
        order = np.argsort(-sim[i])
        rank = int(np.where(order == i)[0][0]) + 1
        ranks.append(rank)
    ranks_arr = np.asarray(ranks, dtype=np.float32)
    return {
        "retrieval_top1": float(np.mean(ranks_arr <= 1)),
        "retrieval_top5": float(np.mean(ranks_arr <= min(5, n))),
        "retrieval_mrr": float(np.mean(1.0 / ranks_arr)),
    }


def _compute_per_sample_table(
    delta_pred: np.ndarray,
    delta_true: np.ndarray,
    M_bio_norm: np.ndarray | None,
    top_ks: Sequence[int],
) -> pd.DataFrame:
    n_samples, n_genes = delta_true.shape
    rows: list[dict[str, float]] = []

    pw_pred = delta_pred @ M_bio_norm.T if M_bio_norm is not None else None
    pw_true = delta_true @ M_bio_norm.T if M_bio_norm is not None else None

    valid_ks = [int(k) for k in top_ks if int(k) <= n_genes]

    for i in range(n_samples):
        p = delta_pred[i]
        t = delta_true[i]
        diff = p - t
        rec: dict[str, float] = {
            "delta_pearson_r": _safe_pearson_1d(p, t),
            "delta_spearman_r": _safe_spearman_1d(p, t),
            "delta_mse": float(np.mean(diff * diff)),
            "delta_mae": float(np.mean(np.abs(diff))),
            "delta_r2": _safe_r2_1d(p, t),
        }

        abs_t = np.abs(t)
        abs_p = np.abs(p)
        order_t = np.argsort(-abs_t)
        order_p = np.argsort(-abs_p)

        for k in valid_ks:
            top_t = order_t[:k]
            top_p = order_p[:k]
            rec[f"deg_top{k}_pearson_r"] = _safe_pearson_1d(p[top_t], t[top_t])
            rec[f"deg_top{k}_mse"] = float(np.mean((p[top_t] - t[top_t]) ** 2))

            sign_t = np.sign(t[top_t])
            sign_p = np.sign(p[top_t])
            nonzero = sign_t != 0
            rec[f"deg_top{k}_direction_acc"] = (
                float(np.mean(sign_p[nonzero] == sign_t[nonzero])) if np.any(nonzero) else 0.0
            )

            set_t = set(top_t.tolist())
            set_p = set(top_p.tolist())
            inter = len(set_t & set_p)
            union = len(set_t | set_p)
            rec[f"deg_top{k}_jaccard"] = float(inter / union) if union > 0 else 0.0
            rec[f"deg_top{k}_recall"] = float(inter / k) if k > 0 else 0.0

        if pw_pred is not None and pw_true is not None:
            pp = pw_pred[i]
            pt = pw_true[i]
            pd_diff = pp - pt
            rec["pathway_pearson_r"] = _safe_pearson_1d(pp, pt)
            rec["pathway_mse"] = float(np.mean(pd_diff * pd_diff))
            rec["pathway_mae"] = float(np.mean(np.abs(pd_diff)))

        rows.append(rec)

    return pd.DataFrame(rows)


def _group_bootstrap_ci(
    per_sample: pd.DataFrame,
    group_labels: Sequence[str],
    metric_cols: Sequence[str],
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    groups = np.asarray([str(g) for g in group_labels])
    uniq_groups = sorted(set(groups))
    n_groups = len(uniq_groups)
    cis: dict[str, dict[str, float]] = {}

    if n_groups < 2 or n_bootstrap <= 0:
        for col in metric_cols:
            m = float(per_sample[col].mean())
            cis[col] = {"mean": m, "ci_low": m, "ci_high": m}
        return cis

    # Precompute group means for fast vectorized clustered bootstrap
    group_means = {col: np.zeros(n_groups, dtype=np.float64) for col in metric_cols}
    group_counts = np.zeros(n_groups, dtype=np.float64)
    for g_idx, g_name in enumerate(uniq_groups):
        mask = groups == g_name
        group_counts[g_idx] = float(mask.sum())
        for col in metric_cols:
            group_means[col][g_idx] = float(per_sample.loc[mask, col].sum())

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_groups, size=(n_bootstrap, n_groups))
    denom = group_counts[draws].sum(axis=1)

    for col in metric_cols:
        boot_vals = group_means[col][draws].sum(axis=1) / np.maximum(denom, 1.0)
        lo, hi = np.percentile(boot_vals, [2.5, 97.5])
        cis[col] = {
            "mean": float(per_sample[col].mean()),
            "ci_low": float(lo),
            "ci_high": float(hi),
        }
    return cis


def evaluate_predictions(
    delta_pred: np.ndarray,
    delta_true: np.ndarray,
    meta_df: pd.DataFrame,
    M_bio_norm: np.ndarray | None,
    group_col: str = "drug",
    top_ks: Sequence[int] = (20, 50, 100),
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate predictions in the common observable delta_log1p space."""
    per_sample = _compute_per_sample_table(
        delta_pred=delta_pred,
        delta_true=delta_true,
        M_bio_norm=M_bio_norm,
        top_ks=top_ks,
    )
    summary: dict[str, float] = {col: float(per_sample[col].mean()) for col in per_sample.columns}
    retrieval = _compute_retrieval_metrics(delta_pred, delta_true)
    summary.update(retrieval)

    # Group-clustered bootstrap CIs on primary metrics
    key_ci_cols = [
        c
        for c in [
            "delta_pearson_r",
            "delta_spearman_r",
            "delta_mse",
            "delta_mae",
            "pathway_pearson_r",
            "pathway_mae",
            f"deg_top{top_ks[1] if len(top_ks) > 1 else top_ks[0]}_pearson_r",
            f"deg_top{top_ks[1] if len(top_ks) > 1 else top_ks[0]}_direction_acc",
        ]
        if c in per_sample.columns
    ]
    group_vals = meta_df[group_col].astype(str).tolist() if group_col in meta_df.columns else ["all"] * len(meta_df)
    bootstrap_cis = _group_bootstrap_ci(
        per_sample=per_sample,
        group_labels=group_vals,
        metric_cols=key_ci_cols,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    # Per-drug and per-cell-line breakdowns
    enriched = per_sample.copy()
    for col in ("drug", "cell_line_id", "combo_id", "dose_uM", "plate"):
        if col in meta_df.columns:
            enriched[col] = meta_df[col].to_numpy()

    per_drug = (
        enriched.groupby("drug", as_index=False)[list(per_sample.columns)].mean()
        if "drug" in enriched.columns
        else pd.DataFrame()
    )
    per_cell = (
        enriched.groupby("cell_line_id", as_index=False)[list(per_sample.columns)].mean()
        if "cell_line_id" in enriched.columns
        else pd.DataFrame()
    )

    return {
        "summary": summary,
        "bootstrap_cis": bootstrap_cis,
        "group_col": group_col,
        "n_test_samples": int(len(per_sample)),
        "per_drug": per_drug,
        "per_cell_line": per_cell,
    }


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def aggregate_multiseed_results(
    run_records: Sequence[Mapping[str, Any]],
    primary_metrics: Sequence[str] = (
        "delta_pearson_r",
        "delta_mse",
        "pathway_pearson_r",
        "pathway_mae",
        "retrieval_mrr",
    ),
) -> tuple[pd.DataFrame, str]:
    """Aggregate per-run JSON metrics into mean ± std tables across seeds."""
    if not run_records:
        return pd.DataFrame(), "No results recorded."

    rows: list[dict[str, Any]] = []
    for rec in run_records:
        row: dict[str, Any] = {
            "split_regime": rec["split_regime"],
            "model_name": rec["model_name"],
            "seed": rec["seed"],
            "n_params": rec.get("n_params", 0),
        }
        for k, v in rec["summary"].items():
            row[k] = v
        rows.append(row)

    raw_df = pd.DataFrame(rows)
    metric_cols = [c for c in raw_df.columns if c not in {"split_regime", "model_name", "seed", "n_params"}]

    agg_rows: list[dict[str, Any]] = []
    md_sections: list[str] = ["# Experiment 1 Summary (Mean ± Std Across Seeds)", ""]

    for regime in sorted(raw_df["split_regime"].unique()):
        sub_r = raw_df[raw_df["split_regime"] == regime]
        md_rows: list[dict[str, Any]] = []
        # Include any available deg_top*_direction_acc in markdown preview
        deg_cols = sorted([c for c in metric_cols if c.endswith("_direction_acc")])
        preview_cols = [c for c in list(primary_metrics) + deg_cols[:1] if c in metric_cols]

        for model_name in sub_r["model_name"].unique():
            sub_m = sub_r[sub_r["model_name"] == model_name]
            agg_entry: dict[str, Any] = {
                "split_regime": regime,
                "model_name": model_name,
                "n_seeds": int(len(sub_m)),
                "n_params_mean": float(sub_m["n_params"].mean()),
            }
            for col in metric_cols:
                vals = sub_m[col].dropna().to_numpy(dtype=np.float64)
                agg_entry[f"{col}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")
                agg_entry[f"{col}_std"] = float(np.std(vals, ddof=0)) if len(vals) else float("nan")
            agg_rows.append(agg_entry)

            md_row: dict[str, Any] = {
                "Model": model_name,
                "Params": f"{int(round(agg_entry['n_params_mean'])):,}",
                "Seeds": int(len(sub_m)),
            }
            for col in preview_cols:
                m = agg_entry[f"{col}_mean"]
                s = agg_entry[f"{col}_std"]
                md_row[col] = f"{m:.4f} ± {s:.4f}" if len(sub_m) > 1 else f"{m:.4f}"
            md_rows.append(md_row)

        md_df = pd.DataFrame(md_rows)
        md_sections.append(f"## Split Regime: `{regime}`")
        md_sections.append("")
        md_sections.append(_df_to_markdown(md_df))
        md_sections.append("")

    return pd.DataFrame(agg_rows), "\n".join(md_sections)
