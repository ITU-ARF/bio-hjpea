"""Streaming Tahoe-100M well-level pseudobulk builder and bundle loader."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from tqdm import tqdm

from bio_hjepa.data.chemistry import parse_drugname_drugconc
from bio_hjepa.utils.io import ensure_dir, load_json, save_json

logger = logging.getLogger(__name__)

_CONTROL_TOKENS = {"DMSO_TF", "DMSO", "VEHICLE", "CONTROL"}


def _pick_column(df: pd.DataFrame, candidates: Sequence[str], required: bool = True) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    if required:
        raise KeyError(f"Could not find any of columns {list(candidates)} in {list(df.columns)}")
    return None


def _is_control_drug(drug_name: str | None) -> bool:
    if drug_name is None:
        return False
    return drug_name.strip().upper() in _CONTROL_TOKENS


def build_tahoe_pseudobulk(
    output_dir: str | Path,
    plates: Sequence[str] | None = ("plate1", "plate2", "plate3", "plate4"),
    min_cells_per_well: int = 25,
    max_cell_lines: int | None = None,
    max_drugs: int | None = None,
    max_cells: int | None = None,
    data_files: str | list[str] | None = None,
    hf_repo: str = "tahoebio/Tahoe-100M",
    seed: int = 42,
) -> Path:
    """Stream `tahoebio/Tahoe-100M` and aggregate into well-level raw-count pseudobulk profiles.

    Saves a self-contained bundle to `output_dir`:
        - `counts.npz`: compressed float32 matrix `counts` of shape (N_wells, N_genes)
        - `metadata.parquet`: per-well experimental metadata
        - `genes.json`: ordered gene symbols, Ensembl IDs, and token IDs
        - `summary.json`: summary counts and filtering statistics
    """
    from datasets import load_dataset

    out = ensure_dir(output_dir)
    logger.info("Loading metadata tables from %s ...", hf_repo)

    gene_meta = load_dataset(hf_repo, "gene_metadata", split="train").to_pandas()
    sample_meta = load_dataset(hf_repo, "sample_metadata", split="train").to_pandas()
    drug_meta = load_dataset(hf_repo, "drug_metadata", split="train").to_pandas()

    # --- Gene mapping ---
    token_col = _pick_column(gene_meta, ["token_id"])
    symbol_col = _pick_column(gene_meta, ["gene_symbol", "hugo_symbol", "symbol"])
    ensembl_col = _pick_column(gene_meta, ["ensembl_id", "ensembl_gene_id"], required=False)

    gene_meta = gene_meta.dropna(subset=[token_col, symbol_col]).copy()
    gene_meta[token_col] = gene_meta[token_col].astype(np.int64)
    gene_meta[symbol_col] = gene_meta[symbol_col].astype(str).str.strip().str.upper()
    gene_meta = gene_meta.sort_values(token_col).drop_duplicates(subset=[token_col], keep="first")

    token_ids = gene_meta[token_col].to_numpy(dtype=np.int64)
    gene_symbols = gene_meta[symbol_col].tolist()
    ensembl_ids = (
        gene_meta[ensembl_col].astype(str).tolist() if ensembl_col is not None else [""] * len(gene_symbols)
    )
    n_genes = len(gene_symbols)
    max_token = int(token_ids.max())
    # Dense lookup table for O(1) vectorized token_id -> column index mapping (-1 means invalid)
    token_to_col = np.full(max_token + 1, -1, dtype=np.int32)
    for col_idx, tid in enumerate(token_ids):
        if tid >= 0:
            token_to_col[tid] = col_idx
    logger.info("Indexed %d genes (max token_id=%d).", n_genes, max_token)

    # --- Drug metadata lookup (SMILES & MOA) ---
    dm_drug_col = _pick_column(drug_meta, ["drug", "drug_name", "name"])
    dm_smiles_col = _pick_column(drug_meta, ["canonical_smiles", "smiles"], required=False)
    dm_moa_col = _pick_column(drug_meta, ["moa-fine", "moa_fine", "moa-broad", "moa"], required=False)
    drug_idx = drug_meta.columns.get_loc(dm_drug_col)
    smiles_idx = drug_meta.columns.get_loc(dm_smiles_col) if dm_smiles_col is not None else None
    moa_idx = drug_meta.columns.get_loc(dm_moa_col) if dm_moa_col is not None else None
    smiles_lookup: dict[str, str] = {}
    moa_lookup: dict[str, str] = {}
    for row in drug_meta.itertuples(index=False):
        dname = str(row[drug_idx]).strip()
        if smiles_idx is not None:
            val = row[smiles_idx]
            if pd.notna(val) and str(val).strip():
                smiles_lookup[dname] = str(val).strip()
        if moa_idx is not None:
            val = row[moa_idx]
            if pd.notna(val) and str(val).strip():
                moa_lookup[dname] = str(val).strip()

    # --- Filter sample metadata ---
    sm_sample_col = _pick_column(sample_meta, ["sample"])
    sm_plate_col = _pick_column(sample_meta, ["plate"])
    sm_drugconc_col = _pick_column(sample_meta, ["drugname_drugconc"], required=False)
    sm_drug_col = _pick_column(sample_meta, ["drug"], required=False)

    sm = sample_meta.copy()
    if plates is not None and len(plates) > 0:
        plate_set = {str(p).strip() for p in plates}
        sm = sm[sm[sm_plate_col].astype(str).str.strip().isin(plate_set)].copy()
        logger.info("Filtered sample_metadata to plates=%s -> %d samples.", sorted(plate_set), len(sm))

    if len(sm) == 0:
        raise ValueError(f"No samples matched requested plates={plates}.")

    sample_info: dict[str, dict[str, Any]] = {}
    n_combo_skipped = 0
    for _, srow in sm.iterrows():
        sample_id = str(srow[sm_sample_col]).strip()
        plate_id = str(srow[sm_plate_col]).strip()
        drug_name: str | None = None
        dose_uM: float | None = None
        is_single = True

        if sm_drugconc_col is not None:
            drug_name, dose_uM, is_single = parse_drugname_drugconc(srow[sm_drugconc_col])
            if not is_single:
                n_combo_skipped += 1
                continue
        if (drug_name is None or not drug_name) and sm_drug_col is not None:
            raw_d = srow[sm_drug_col]
            if pd.notna(raw_d):
                drug_name = str(raw_d).strip()
        if drug_name is None or not drug_name:
            continue

        is_ctrl = _is_control_drug(drug_name)
        if dose_uM is None:
            dose_uM = 0.0 if is_ctrl else np.nan

        sample_info[sample_id] = {
            "plate": plate_id,
            "drug": drug_name,
            "dose_uM": float(dose_uM) if pd.notna(dose_uM) else np.nan,
            "is_control": bool(is_ctrl),
        }

    # Optional drug subsetting (always retaining controls)
    rng = np.random.default_rng(seed)
    if max_drugs is not None:
        all_drugs = sorted({v["drug"] for v in sample_info.values() if not v["is_control"]})
        if len(all_drugs) > max_drugs:
            keep_drugs = set(rng.choice(all_drugs, size=max_drugs, replace=False).tolist())
            sample_info = {
                sid: info
                for sid, info in sample_info.items()
                if info["is_control"] or info["drug"] in keep_drugs
            }
            logger.info("Subsampled to %d treated drugs (+ controls) -> %d samples.", len(keep_drugs), len(sample_info))

    selected_samples = set(sample_info.keys())
    logger.info(
        "Selected %d single-agent/control samples (skipped %d multi-drug combinations).",
        len(selected_samples),
        n_combo_skipped,
    )

    # --- Stream expression_data ---
    logger.info("Streaming expression_data from %s ...", hf_repo)
    load_kwargs: dict[str, Any] = {"split": "train", "streaming": True}
    if data_files is not None:
        load_kwargs["data_files"] = data_files
    expr_ds = load_dataset(hf_repo, **load_kwargs)

    # Accumulators keyed by (plate, sample, cell_line_id)
    well_sums: dict[tuple[str, str, str], np.ndarray] = {}
    well_counts: dict[tuple[str, str, str], int] = {}
    well_extra: dict[tuple[str, str, str], dict[str, str]] = {}
    selected_cell_lines: set[str] | None = None
    allowed_cell_line_set: set[str] | None = None
    n_seen = 0
    n_kept = 0
    n_cls_tokens_dropped = 0

    pbar = tqdm(expr_ds, desc="Aggregating pseudobulk wells", unit="cells")
    for row in pbar:
        if max_cells is not None and n_kept >= max_cells:
            break
        n_seen += 1

        sid = str(row["sample"]).strip()
        if sid not in selected_samples:
            continue

        cl_id = str(row["cell_line_id"]).strip()
        if max_cell_lines is not None:
            if selected_cell_lines is None:
                selected_cell_lines = set()
            if cl_id not in selected_cell_lines:
                if len(selected_cell_lines) >= max_cell_lines:
                    continue
                selected_cell_lines.add(cl_id)

        sinfo = sample_info[sid]
        plate_row = row.get("plate")
        plate_id = str(plate_row if plate_row is not None and str(plate_row).strip() else sinfo["plate"]).strip()
        wkey = (plate_id, sid, cl_id)

        genes_arr = np.asarray(row["genes"], dtype=np.int64)
        expr_arr = np.asarray(row["expressions"], dtype=np.float32)

        if genes_arr.size == 0 or expr_arr.size == 0:
            continue
        if genes_arr.size != expr_arr.size:
            min_len = min(genes_arr.size, expr_arr.size)
            genes_arr = genes_arr[:min_len]
            expr_arr = expr_arr[:min_len]

        # Tahoe-100M includes a special CLS marker at index 0 with expression == -2.0.
        # Filter strictly to expr > 0 and valid in-range gene token IDs.
        pos_mask = expr_arr > 0.0
        n_cls_tokens_dropped += int((expr_arr < 0.0).sum())
        if not np.any(pos_mask):
            continue

        g_pos = genes_arr[pos_mask]
        e_pos = expr_arr[pos_mask]
        range_mask = (g_pos >= 0) & (g_pos <= max_token)
        if not np.any(range_mask):
            continue

        g_pos = g_pos[range_mask]
        e_pos = e_pos[range_mask]
        cols = token_to_col[g_pos]
        valid_mask = cols >= 0
        if not np.any(valid_mask):
            continue

        cols = cols[valid_mask]
        e_pos = e_pos[valid_mask]

        acc = well_sums.get(wkey)
        if acc is None:
            acc = np.zeros(n_genes, dtype=np.float32)
            well_sums[wkey] = acc
            well_counts[wkey] = 0
            drug_row = row.get("drug")
            if drug_row is None or not str(drug_row).strip():
                drug_row = sinfo["drug"]
            drug_name = str(drug_row).strip() if pd.notna(drug_row) else sinfo["drug"]
            # Fallback to drug_metadata lookup if row-level SMILES is missing
            smi = row.get("canonical_smiles")
            if smi is not None and isinstance(smi, str) and smi.strip():
                smi_str = smi.strip()
            else:
                smi_str = smiles_lookup.get(sinfo["drug"], smiles_lookup.get(drug_name, ""))
            moa = row.get("moa-fine")
            if moa is not None and isinstance(moa, str) and moa.strip():
                moa_str = moa.strip()
            else:
                moa_str = moa_lookup.get(sinfo["drug"], moa_lookup.get(drug_name, ""))
            well_extra[wkey] = {
                "drug": sinfo["drug"] or drug_name,
                "canonical_smiles": smi_str,
                "moa_fine": moa_str,
            }

        np.add.at(acc, cols, e_pos)
        well_counts[wkey] += 1
        n_kept += 1

        if n_kept % 25000 == 0:
            pbar.set_postfix(kept=n_kept, wells=len(well_sums))
        if max_cells is not None and n_kept >= max_cells:
            break

    pbar.close()
    if max_cell_lines is not None and selected_cell_lines is not None:
        allowed_cell_line_set = selected_cell_lines
    logger.info(
        "Streaming finished: scanned=%d cells, kept=%d cells, negative_marker_entries_dropped=%d, raw_wells=%d.",
        n_seen,
        n_kept,
        n_cls_tokens_dropped,
        len(well_sums),
    )

    # --- Filter by min_cells_per_well and assemble bundle ---
    records: list[dict[str, Any]] = []
    count_rows: list[np.ndarray] = []
    for (plate_id, sid, cl_id) in sorted(well_sums.keys()):
        n_cells = well_counts[(plate_id, sid, cl_id)]
        if n_cells < min_cells_per_well:
            continue
        sinfo = sample_info[sid]
        extra = well_extra[(plate_id, sid, cl_id)]
        drug_name = sinfo["drug"]
        dose_uM = sinfo["dose_uM"]
        is_ctrl = sinfo["is_control"]
        if not is_ctrl and (dose_uM is None or np.isnan(dose_uM)):
            continue
        well_id = f"{plate_id}__{sid}__{cl_id}"
        records.append(
            {
                "well_id": well_id,
                "plate": plate_id,
                "sample": sid,
                "cell_line_id": cl_id,
                "drug": drug_name,
                "dose_uM": float(0.0 if is_ctrl else dose_uM),
                "is_control": bool(is_ctrl),
                "n_cells": int(n_cells),
                "canonical_smiles": extra["canonical_smiles"],
                "moa_fine": extra["moa_fine"],
            }
        )
        count_rows.append(well_sums[(plate_id, sid, cl_id)].astype(np.float32))

    if not count_rows:
        raise RuntimeError(
            f"No pseudobulk wells remained after min_cells_per_well={min_cells_per_well} filtering."
        )

    counts = np.stack(count_rows, axis=0).astype(np.float32)
    meta_df = pd.DataFrame(records)

    np.savez_compressed(out / "counts.npz", counts=counts)
    meta_df.to_parquet(out / "metadata.parquet", index=False)
    save_json(
        {
            "gene_symbols": gene_symbols,
            "ensembl_ids": ensembl_ids,
            "token_ids": token_ids.tolist(),
        },
        out / "genes.json",
    )

    summary = {
        "hf_repo": hf_repo,
        "plates": list(plates) if plates is not None else None,
        "min_cells_per_well": min_cells_per_well,
        "n_cells_scanned": n_seen,
        "n_cells_kept": n_kept,
        "n_cls_tokens_dropped": n_cls_tokens_dropped,
        "n_wells_raw": len(well_sums),
        "n_wells_final": int(len(meta_df)),
        "n_control_wells": int(meta_df["is_control"].sum()),
        "n_treated_wells": int((~meta_df["is_control"]).sum()),
        "n_genes": n_genes,
        "n_cell_lines": int(meta_df["cell_line_id"].nunique()),
        "n_drugs_treated": int(meta_df.loc[~meta_df["is_control"], "drug"].nunique()),
        "n_plates": int(meta_df["plate"].nunique()),
        "allowed_cell_lines": sorted(allowed_cell_line_set) if allowed_cell_line_set else None,
    }
    save_json(summary, out / "summary.json")
    logger.info("Saved Tahoe-100M pseudobulk bundle to %s (wells=%d, genes=%d).", out, len(meta_df), n_genes)
    return out


def load_pseudobulk_bundle(
    bundle_dir: str | Path,
) -> tuple[np.ndarray, pd.DataFrame, list[str], dict[str, list[str]] | None]:
    """Load a cached pseudobulk bundle created by `build_tahoe_pseudobulk` or `generate_synthetic_bundle`.

    Returns:
        (counts_raw, metadata_df, gene_symbols, optional_pathway_to_genes)
    """
    bdir = Path(bundle_dir)
    if not bdir.is_dir():
        raise FileNotFoundError(f"Pseudobulk bundle directory does not exist: {bdir}")

    npz_path = bdir / "counts.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing counts.npz in {bdir}")
    with np.load(npz_path) as data:
        counts = data["counts"].astype(np.float32)

    meta_path = bdir / "metadata.parquet"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing metadata.parquet in {bdir}")
    meta_df = pd.read_parquet(meta_path)

    genes_path = bdir / "genes.json"
    if not genes_path.is_file():
        raise FileNotFoundError(f"Missing genes.json in {bdir}")
    genes_obj = load_json(genes_path)
    gene_symbols = [str(g).strip().upper() for g in genes_obj["gene_symbols"]]

    pathway_path = bdir / "pathways.json"
    pathway_to_genes: dict[str, list[str]] | None = None
    if pathway_path.is_file():
        pathway_to_genes = load_json(pathway_path)

    if counts.shape[0] != len(meta_df):
        raise ValueError(
            f"Bundle mismatch: counts has {counts.shape[0]} rows but metadata has {len(meta_df)} rows."
        )
    if counts.shape[1] != len(gene_symbols):
        raise ValueError(
            f"Bundle mismatch: counts has {counts.shape[1]} cols but genes.json has {len(gene_symbols)} symbols."
        )
    return counts, meta_df, gene_symbols, pathway_to_genes
