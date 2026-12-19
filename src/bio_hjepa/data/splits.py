"""Leakage-free control pairing, OOD splitting, and training-only preprocessing."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def cpm_log1p(counts: np.ndarray, scale: float = 1e4) -> np.ndarray:
    """Per-sample CPM + log1p normalization (strictly sample-independent, zero leakage)."""
    row_sums = counts.sum(axis=1, keepdims=True)
    safe_sums = np.where(row_sums > 0.0, row_sums, 1.0)
    cpm = (counts / safe_sums) * scale
    return np.log1p(np.maximum(cpm, 0.0)).astype(np.float32)


@dataclass
class PairedPseudobulk:
    """Treated wells paired with plate- and cell-line-matched DMSO vehicle controls."""

    x_ctrl_log1p: np.ndarray          # (N_treated, G_all) mean matched control per (plate, cell_line)
    x_treat_log1p: np.ndarray         # (N_treated, G_all) treated well profile
    delta_log1p: np.ndarray           # (N_treated, G_all) x_treat - x_ctrl
    meta: pd.DataFrame                # (N_treated, ...) metadata with `combo_id` and `n_matched_controls`
    ctrl_pool_log1p: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)
    n_dropped_no_ctrl: int = 0


def pair_treated_with_controls(
    counts_raw: np.ndarray,
    metadata: pd.DataFrame,
    cpm_scale: float = 1e4,
) -> PairedPseudobulk:
    """Normalize per well and pair every treated well with matched (plate, cell_line_id) DMSO controls."""
    x_log = cpm_log1p(counts_raw, scale=cpm_scale)
    is_ctrl = metadata["is_control"].to_numpy(dtype=bool)

    ctrl_indices = np.where(is_ctrl)[0]
    treat_indices = np.where(~is_ctrl)[0]
    if len(ctrl_indices) == 0:
        raise ValueError("No DMSO_TF vehicle control wells found in metadata.")
    if len(treat_indices) == 0:
        raise ValueError("No treated wells found in metadata.")

    ctrl_groups: dict[tuple[str, str], list[int]] = {}
    for idx in ctrl_indices:
        key = (str(metadata.iloc[idx]["plate"]).strip(), str(metadata.iloc[idx]["cell_line_id"]).strip())
        ctrl_groups.setdefault(key, []).append(int(idx))

    ctrl_means: dict[tuple[str, str], np.ndarray] = {}
    ctrl_pool: dict[tuple[str, str], np.ndarray] = {}
    for key, idxs in ctrl_groups.items():
        mat = x_log[idxs]
        ctrl_pool[key] = mat
        ctrl_means[key] = mat.mean(axis=0).astype(np.float32)

    kept_treat_idxs: list[int] = []
    ctrl_rows: list[np.ndarray] = []
    n_ctrl_counts: list[int] = []
    n_dropped = 0

    for idx in treat_indices:
        key = (str(metadata.iloc[idx]["plate"]).strip(), str(metadata.iloc[idx]["cell_line_id"]).strip())
        if key not in ctrl_means:
            n_dropped += 1
            continue
        kept_treat_idxs.append(int(idx))
        ctrl_rows.append(ctrl_means[key])
        n_ctrl_counts.append(len(ctrl_groups[key]))

    if n_dropped > 0:
        logger.warning(
            "Dropped %d / %d treated wells with no plate- and cell-line-matched DMSO control.",
            n_dropped,
            len(treat_indices),
        )
    if not kept_treat_idxs:
        raise RuntimeError("No treated wells had matching (plate, cell_line_id) vehicle controls.")

    x_ctrl = np.stack(ctrl_rows, axis=0).astype(np.float32)
    x_treat = x_log[kept_treat_idxs].astype(np.float32)
    delta = (x_treat - x_ctrl).astype(np.float32)

    paired_meta = metadata.iloc[kept_treat_idxs].reset_index(drop=True).copy()
    paired_meta["n_matched_controls"] = n_ctrl_counts
    paired_meta["combo_id"] = (
        paired_meta["drug"].astype(str) + "__" + paired_meta["cell_line_id"].astype(str)
    )
    paired_meta["ctrl_key_plate"] = paired_meta["plate"].astype(str).str.strip()
    paired_meta["ctrl_key_cl"] = paired_meta["cell_line_id"].astype(str).str.strip()

    logger.info(
        "Paired %d treated wells with %d (plate, cell_line) control pools (dropped %d unmatched).",
        len(paired_meta),
        len(ctrl_means),
        n_dropped,
    )
    return PairedPseudobulk(
        x_ctrl_log1p=x_ctrl,
        x_treat_log1p=x_treat,
        delta_log1p=delta,
        meta=paired_meta,
        ctrl_pool_log1p=ctrl_pool,
        n_dropped_no_ctrl=n_dropped,
    )


def _split_groups(
    groups: Sequence[str],
    val_frac: float,
    test_frac: float,
    rng: np.random.Generator,
) -> tuple[set[str], set[str], set[str]]:
    uniq = sorted(set(groups))
    n = len(uniq)
    if n < 3:
        raise ValueError(f"Need at least 3 unique groups for train/val/test split, got {n}.")
    shuffled = rng.permutation(uniq).tolist()
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    if n_test + n_val >= n:
        n_test = max(1, min(n_test, n - 2))
        n_val = max(1, min(n_val, n - n_test - 1))
    test_set = set(shuffled[:n_test])
    val_set = set(shuffled[n_test : n_test + n_val])
    train_set = set(shuffled[n_test + n_val :])
    return train_set, val_set, test_set


def make_ood_splits(
    paired_meta: pd.DataFrame,
    drug_to_scaffold: Mapping[str, str],
    split_regime: str,
    seed: int = 0,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Create leakage-free train/val/test indices for one OOD regime.

    Regimes:
        - `unseen_drug`: splits by Bemis-Murcko scaffold group (so both scaffolds AND drugs
          are strictly disjoint across train/val/test).
        - `unseen_cell_line`: splits by `cell_line_id`.
        - `unseen_combo`: splits by `(drug, cell_line_id)` pair, keeping coverage of drugs and
          cell lines in train whenever possible.
    """
    rng = np.random.default_rng(seed)
    drugs = paired_meta["drug"].astype(str).tolist()
    cell_lines = paired_meta["cell_line_id"].astype(str).tolist()
    scaffolds = [drug_to_scaffold.get(d, f"__NOSMI__{d}") for d in drugs]
    combos = paired_meta["combo_id"].astype(str).tolist()

    if split_regime == "unseen_drug":
        # If there are very few distinct scaffolds (< 3), fall back to drug identity with warning
        if len(set(scaffolds)) >= 3:
            group_vals = scaffolds
            grouping_type = "murcko_scaffold"
        else:
            logger.warning(
                "Only %d unique Murcko scaffolds found; falling back to drug-identity grouping.",
                len(set(scaffolds)),
            )
            group_vals = drugs
            grouping_type = "drug_id_fallback"
        train_g, val_g, test_g = _split_groups(group_vals, val_frac, test_frac, rng)
        train_idx = np.array([i for i, g in enumerate(group_vals) if g in train_g], dtype=np.int64)
        val_idx = np.array([i for i, g in enumerate(group_vals) if g in val_g], dtype=np.int64)
        test_idx = np.array([i for i, g in enumerate(group_vals) if g in test_g], dtype=np.int64)
        eval_group_col = "drug"

    elif split_regime == "unseen_cell_line":
        grouping_type = "cell_line_id"
        train_g, val_g, test_g = _split_groups(cell_lines, val_frac, test_frac, rng)
        train_idx = np.array([i for i, g in enumerate(cell_lines) if g in train_g], dtype=np.int64)
        val_idx = np.array([i for i, g in enumerate(cell_lines) if g in val_g], dtype=np.int64)
        test_idx = np.array([i for i, g in enumerate(cell_lines) if g in test_g], dtype=np.int64)
        eval_group_col = "cell_line_id"

    elif split_regime == "unseen_combo":
        grouping_type = "drug_cell_combo"
        uniq_combos = sorted(set(combos))
        n_total = len(uniq_combos)
        if n_total < 3:
            raise ValueError(f"Need at least 3 unique (drug, cell_line) combos, got {n_total}.")
        n_test = max(1, int(round(n_total * test_frac)))
        n_val = max(1, int(round(n_total * val_frac)))
        if n_test + n_val >= n_total:
            n_test = max(1, min(n_test, n_total - 2))
            n_val = max(1, min(n_val, n_total - n_test - 1))

        # Greedy coverage-preserving holdout: only place a combo in test/val if both its
        # drug and cell line still have >= 1 combo remaining in train.
        combo_to_dc = {}
        drug_counts: dict[str, int] = {}
        cl_counts: dict[str, int] = {}
        for row_d, row_cl, row_c in zip(drugs, cell_lines, combos):
            if row_c not in combo_to_dc:
                combo_to_dc[row_c] = (row_d, row_cl)
                drug_counts[row_d] = drug_counts.get(row_d, 0) + 1
                cl_counts[row_cl] = cl_counts.get(row_cl, 0) + 1

        perm_combos = rng.permutation(uniq_combos).tolist()
        test_set: set[str] = set()
        val_set: set[str] = set()

        for c in perm_combos:
            d, cl = combo_to_dc[c]
            if drug_counts[d] > 1 and cl_counts[cl] > 1:
                if len(test_set) < n_test:
                    test_set.add(c)
                    drug_counts[d] -= 1
                    cl_counts[cl] -= 1
                elif len(val_set) < n_val:
                    val_set.add(c)
                    drug_counts[d] -= 1
                    cl_counts[cl] -= 1
            if len(test_set) >= n_test and len(val_set) >= n_val:
                break

        # Top up if strict coverage could not satisfy desired sizes
        for c in perm_combos:
            if c in test_set or c in val_set:
                continue
            if len(test_set) < n_test:
                test_set.add(c)
            elif len(val_set) < n_val:
                val_set.add(c)
            else:
                break

        train_set = set(uniq_combos) - test_set - val_set
        train_idx = np.array([i for i, g in enumerate(combos) if g in train_set], dtype=np.int64)
        val_idx = np.array([i for i, g in enumerate(combos) if g in val_set], dtype=np.int64)
        test_idx = np.array([i for i, g in enumerate(combos) if g in test_set], dtype=np.int64)
        eval_group_col = "combo_id"
    else:
        raise ValueError(f"Unknown split_regime={split_regime!r}.")

    # Build strict overlap audit & untreated control availability report
    def _subset_sets(idxs: np.ndarray):
        sub_drugs = {drugs[i] for i in idxs}
        sub_cl = {cell_lines[i] for i in idxs}
        sub_scaf = {scaffolds[i] for i in idxs}
        sub_combo = {combos[i] for i in idxs}
        return sub_drugs, sub_cl, sub_scaf, sub_combo

    tr_d, tr_cl, tr_sc, tr_cb = _subset_sets(train_idx)
    va_d, va_cl, va_sc, va_cb = _subset_sets(val_idx)
    te_d, te_cl, te_sc, te_cb = _subset_sets(test_idx)

    # Zero-index overlap sanity checks
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(val_idx) & set(test_idx)) == 0

    report: dict[str, Any] = {
        "split_regime": split_regime,
        "grouping_type": grouping_type,
        "eval_group_col": eval_group_col,
        "seed": int(seed),
        "n_wells": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "n_drugs": {"train": len(tr_d), "val": len(va_d), "test": len(te_d)},
        "n_scaffolds": {"train": len(tr_sc), "val": len(va_sc), "test": len(te_sc)},
        "n_cell_lines": {"train": len(tr_cl), "val": len(va_cl), "test": len(te_cl)},
        "n_combos": {"train": len(tr_cb), "val": len(va_cb), "test": len(te_cb)},
        "overlap_train_test": {
            "drugs": len(tr_d & te_d),
            "scaffolds": len(tr_sc & te_sc),
            "cell_lines": len(tr_cl & te_cl),
            "combos": len(tr_cb & te_cb),
        },
        "overlap_train_val": {
            "drugs": len(tr_d & va_d),
            "scaffolds": len(tr_sc & va_sc),
            "cell_lines": len(tr_cl & va_cl),
            "combos": len(tr_cb & va_cb),
        },
        "untreated_controls_available_for_heldout_contexts": True,
        "control_availability_note": (
            "Plate- and cell-line-matched untreated DMSO_TF control profiles are provided "
            "as model input x_ctrl for train, val, and test wells (including held-out cell lines)."
        ),
    }

    return {"train": train_idx, "val": val_idx, "test": test_idx}, report


class SplitPreprocessor:
    """Training-only gene selection (HVG) and input/dose standardization."""

    def __init__(
        self,
        n_hvgs: int = 2000,
        restrict_to_pathway_genes: bool = True,
        eps: float = 1e-6,
    ) -> None:
        self.n_hvgs = n_hvgs
        self.restrict_to_pathway_genes = restrict_to_pathway_genes
        self.eps = eps

        self.selected_gene_indices: np.ndarray | None = None
        self.selected_gene_symbols: list[str] = []
        self.ctrl_mean: np.ndarray | None = None
        self.ctrl_std: np.ndarray | None = None
        self.dose_mean: float = 0.0
        self.dose_std: float = 1.0

    def fit(
        self,
        x_ctrl_train: np.ndarray,
        x_treat_train: np.ndarray,
        dose_train_uM: np.ndarray,
        gene_symbols: Sequence[str],
        pathway_gene_set: set[str] | None = None,
    ) -> "SplitPreprocessor":
        """Fit HVG selection and normalization statistics strictly on the training split."""
        n_genes_all = x_ctrl_train.shape[1]
        candidate_idxs = np.arange(n_genes_all, dtype=np.int64)

        if self.restrict_to_pathway_genes and pathway_gene_set:
            annotated = np.array(
                [i for i, g in enumerate(gene_symbols) if g.upper() in pathway_gene_set],
                dtype=np.int64,
            )
            if len(annotated) >= min(self.n_hvgs, 50):
                candidate_idxs = annotated
            else:
                logger.warning(
                    "Only %d genes found in pathway annotation set; keeping all %d genes as HVG candidates.",
                    len(annotated),
                    n_genes_all,
                )

        # Compute variance on combined train profiles (control + treated)
        sub_ctrl = x_ctrl_train[:, candidate_idxs]
        sub_treat = x_treat_train[:, candidate_idxs]
        delta_train = sub_treat - sub_ctrl
        # Blend expression variance and perturbation-delta variance equally so responsive genes are kept
        expr_var = np.var(np.concatenate([sub_ctrl, sub_treat], axis=0), axis=0)
        delta_var = np.var(delta_train, axis=0)
        score = expr_var / (np.median(expr_var) + self.eps) + delta_var / (np.median(delta_var) + self.eps)

        k = min(self.n_hvgs, len(candidate_idxs))
        top_local = np.argsort(score)[-k:]
        # Preserve original deterministic gene ordering
        selected = np.sort(candidate_idxs[top_local])

        self.selected_gene_indices = selected
        self.selected_gene_symbols = [str(gene_symbols[i]).upper() for i in selected]

        x_ctrl_sel = x_ctrl_train[:, selected]
        self.ctrl_mean = x_ctrl_sel.mean(axis=0).astype(np.float32)
        self.ctrl_std = np.maximum(x_ctrl_sel.std(axis=0), 0.1).astype(np.float32)

        log_dose = np.log10(np.maximum(dose_train_uM.astype(np.float32), 0.0) + 1e-4)
        self.dose_mean = float(log_dose.mean())
        self.dose_std = float(max(log_dose.std(), 1e-3))
        return self

    def transform_arrays(
        self,
        x_ctrl: np.ndarray,
        x_treat: np.ndarray,
        dose_uM: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Slice selected genes and return both standardized inputs and raw log1p delta targets."""
        if self.selected_gene_indices is None or self.ctrl_mean is None or self.ctrl_std is None:
            raise RuntimeError("SplitPreprocessor must be fit() before transform_arrays().")

        idx = self.selected_gene_indices
        x_ctrl_raw = x_ctrl[:, idx].astype(np.float32)
        x_treat_raw = x_treat[:, idx].astype(np.float32)
        delta_raw = (x_treat_raw - x_ctrl_raw).astype(np.float32)

        x_ctrl_norm = ((x_ctrl_raw - self.ctrl_mean) / self.ctrl_std).astype(np.float32)
        x_treat_norm = ((x_treat_raw - self.ctrl_mean) / self.ctrl_std).astype(np.float32)

        log_dose = np.log10(np.maximum(dose_uM.astype(np.float32), 0.0) + 1e-4)
        log_dose_norm = ((log_dose - self.dose_mean) / self.dose_std).astype(np.float32).reshape(-1, 1)

        return {
            "x_ctrl_norm": x_ctrl_norm,
            "x_treat_norm": x_treat_norm,
            "x_ctrl_raw": x_ctrl_raw,
            "delta_raw": delta_raw,
            "log_dose_norm": log_dose_norm,
        }
