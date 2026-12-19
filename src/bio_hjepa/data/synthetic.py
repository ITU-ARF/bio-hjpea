"""Biologically structured synthetic pseudobulk dataset matching the Tahoe-100M bundle schema.

Useful for:
  1. Fast remote end-to-end smoke testing (<60s) before streaming Tahoe-100M.
  2. Positive-control verification that Bio-HJEPA outperforms Random-HJEPA when
     the true data-generating process follows a hierarchical gene-pathway-cell structure.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from bio_hjepa.data.chemistry import smiles_to_morgan_fp
from bio_hjepa.utils.io import ensure_dir, save_json

logger = logging.getLogger(__name__)

# Valid, chemically diverse small-molecule SMILES grouped into scaffold families.
# Structurally related compounds share core scaffolds so RDKit scaffold splitting
# and Morgan fingerprint generalization work identically to real Tahoe-100M drugs.
_SCAFFOLD_FAMILIES: list[list[str]] = [
    # Family 0: Quinoline / isoquinoline analogs
    [
        "c1ccc2ncccc2c1",
        "Cc1ccc2ncccc2c1",
        "COc1ccc2ncccc2c1",
        "Clc1ccc2ncccc2c1",
        "O=C(O)c1cc2ccccc2nc1",
        "Nc1ccc2ncccc2c1",
    ],
    # Family 1: Benzimidazole analogs
    [
        "c1ccc2[nH]cnc2c1",
        "Cc1ccc2[nH]cnc2c1",
        "COc1ccc2[nH]cnc2c1",
        "Fc1ccc2[nH]cnc2c1",
        "Cc1nc2ccccc2[nH]1",
        "O=C(N)c1ccc2[nH]cnc2c1",
    ],
    # Family 2: Indole analogs
    [
        "c1ccc2[nH]ccc2c1",
        "Cc1c[nH]c2ccccc12",
        "COc1ccc2[nH]ccc2c1",
        "O=C(O)Cc1c[nH]c2ccccc12",
        "Clc1ccc2[nH]ccc2c1",
        "Nc1c[nH]c2ccccc12",
    ],
    # Family 3: Pyridine / nicotinamide analogs
    [
        "c1ccncc1",
        "O=C(N)c1cccnc1",
        "Cc1cccnc1C(=O)N",
        "COc1cccnc1",
        "Clc1cccnc1",
        "Fc1ccc(C(=O)N)nc1",
    ],
    # Family 4: Pyrimidine analogs
    [
        "c1cncnc1",
        "Nc1ccncn1",
        "Cc1ccnc(N)n1",
        "COc1ncnc(N)c1",
        "Clc1nc(N)ncc1",
        "O=c1[nH]ccc(=O)[nH]1",
    ],
    # Family 5: Biphenyl / stilbene-like analogs
    [
        "c1ccc(-c2ccccc2)cc1",
        "Cc1ccc(-c2ccccc2)cc1",
        "COc1ccc(-c2ccc(O)cc2)cc1",
        "Clc1ccc(-c2ccccc2)cc1",
        "O=C(O)c1ccc(-c2ccccc2)cc1",
        "Nc1ccc(-c2ccccc2)cc1",
    ],
    # Family 6: Sulfonamide / benzenesulfonamide analogs
    [
        "NS(=O)(=O)c1ccccc1",
        "Cc1ccc(S(N)(=O)=O)cc1",
        "COc1ccc(S(N)(=O)=O)cc1",
        "Clc1ccc(S(N)(=O)=O)cc1",
        "Nc1ccc(S(N)(=O)=O)cc1",
        "O=C(O)c1ccc(S(N)(=O)=O)cc1",
    ],
    # Family 7: Coumarin / benzopyranone analogs
    [
        "O=c1ccc2ccccc2o1",
        "Cc1cc(=O)oc2ccccc12",
        "COc1ccc2ccc(=O)oc2c1",
        "Oc1ccc2ccc(=O)oc2c1",
        "Clc1ccc2ccc(=O)oc2c1",
        "O=c1cc(C)oc2ccc(O)cc12",
    ],
]


def generate_synthetic_bundle(
    output_dir: str | Path,
    n_genes: int = 160,
    n_pathways: int = 24,
    n_cell_lines: int = 10,
    n_drugs: int = 24,
    n_plates: int = 2,
    n_replicates: int = 2,
    doses_uM: Sequence[float] = (0.05, 0.5, 5.0),
    mean_genes_per_pathway: int = 16,
    signal_strength: float = 1.6,
    noise_std: float = 0.15,
    plate_effect_std: float = 0.12,
    seed: int = 123,
    fp_bits: int = 256,
) -> Path:
    """Generate a biologically structured synthetic pseudobulk bundle on disk."""
    out = ensure_dir(output_dir)
    rng = np.random.default_rng(seed)

    gene_symbols = [f"SYN_G{i:04d}" for i in range(n_genes)]

    # Build overlapping biological pathways (clustered + slight cross-talk for realism)
    M_bio = np.zeros((n_pathways, n_genes), dtype=np.float32)
    pathway_to_genes: dict[str, list[str]] = {}
    centers = np.linspace(0, n_genes - 1, n_pathways, dtype=int)
    half_win = max(mean_genes_per_pathway // 2, 2)
    for p in range(n_pathways):
        c = int(centers[p])
        core = [(c + offset) % n_genes for offset in range(-half_win, half_win)]
        # Add a few random overlapping genes
        n_extra = max(1, mean_genes_per_pathway // 6)
        extra = rng.choice(n_genes, size=min(n_extra, n_genes), replace=False).tolist()
        member_idx = sorted(set(core + extra))
        M_bio[p, member_idx] = 1.0
        pathway_to_genes[f"SYN_PATHWAY_{p:03d}"] = [gene_symbols[i] for i in member_idx]

    # Assign drugs from scaffold families; drugs in the same family share pathway targets
    # (driven smoothly by Morgan fingerprint projection -> learnable chemistry-to-pathway map).
    all_smiles: list[tuple[int, str]] = []
    for fam_idx, fam in enumerate(_SCAFFOLD_FAMILIES):
        for smi in fam:
            all_smiles.append((fam_idx, smi))
    if n_drugs > len(all_smiles):
        raise ValueError(f"Requested n_drugs={n_drugs} exceeds built-in SMILES bank ({len(all_smiles)}).")

    # Interleave families so even small n_drugs covers multiple distinct scaffolds
    selected_entries: list[tuple[int, str]] = []
    max_per_fam = max(len(f) for f in _SCAFFOLD_FAMILIES)
    for slot in range(max_per_fam):
        for fam_idx, fam in enumerate(_SCAFFOLD_FAMILIES):
            if slot < len(fam):
                selected_entries.append((fam_idx, fam[slot]))
            if len(selected_entries) == n_drugs:
                break
        if len(selected_entries) == n_drugs:
            break

    drug_names = [f"SynDrug_{i:02d}" for i in range(n_drugs)]
    drug_smiles = [entry[1] for entry in selected_entries]
    drug_families = [entry[0] for entry in selected_entries]

    fps = np.stack([smiles_to_morgan_fp(smi, n_bits=fp_bits, radius=2)[0] for smi in drug_smiles], axis=0)
    # Chemistry-to-pathway weight matrix (low-rank + family coherence)
    W_fp_to_p = rng.normal(0.0, 1.0 / np.sqrt(max(fp_bits, 1)), size=(fp_bits, n_pathways)).astype(np.float32)
    raw_p_effect = fps @ W_fp_to_p
    # Add explicit family pathway specificity so scaffold-held-out compounds share mechanistic structure
    fam_to_p = rng.normal(0.0, 0.4, size=(len(_SCAFFOLD_FAMILIES), n_pathways)).astype(np.float32)
    for i, fam_idx in enumerate(drug_families):
        # Sparsify to top active pathways per drug
        eff = raw_p_effect[i] + fam_to_p[fam_idx]
        keep_k = max(2, n_pathways // 6)
        top_idx = np.argsort(np.abs(eff))[-keep_k:]
        sparse_eff = np.zeros(n_pathways, dtype=np.float32)
        sparse_eff[top_idx] = eff[top_idx]
        norm = np.linalg.norm(sparse_eff) + 1e-6
        raw_p_effect[i] = sparse_eff / norm

    # Cell line baseline states (large cell-identity variation, mimicking real Tahoe-100M)
    cell_pathway_basal = rng.normal(0.0, 1.0, size=(n_cell_lines, n_pathways)).astype(np.float32)
    gene_basal = 3.2 + (cell_pathway_basal @ M_bio) * 0.45 + rng.normal(0.0, 0.25, size=(n_cell_lines, n_genes))
    # Context-dependent pathway sensitivity (gating in [0.5, 1.5])
    cell_pathway_sens = np.clip(0.8 + 0.5 * np.tanh(cell_pathway_basal), 0.35, 1.65).astype(np.float32)

    # Signed gene weights within each pathway
    gene_dir = rng.choice([-1.0, 1.0], size=(n_pathways, n_genes)).astype(np.float32) * M_bio
    # Normalize per-pathway contribution magnitude
    row_norm = np.maximum(M_bio.sum(axis=1, keepdims=True), 1.0)
    W_p_to_g = (gene_dir / np.sqrt(row_norm)).astype(np.float32)

    # Plate effects
    plate_effects = rng.normal(0.0, plate_effect_std, size=(n_plates, n_genes)).astype(np.float32)

    # Generate pseudobulk raw counts via exp(log_expr) * library_scale
    records: list[dict] = []
    count_rows: list[np.ndarray] = []
    library_scale = 200.0

    for p_idx in range(n_plates):
        plate_id = f"syn_plate{p_idx + 1}"
        for cl_idx in range(n_cell_lines):
            cl_id = f"SYN_CL_{cl_idx:02d}"
            base_log = gene_basal[cl_idx] + plate_effects[p_idx]

            # Vehicle DMSO controls (multiple replicate wells per plate/cell line)
            for rep in range(n_replicates):
                log_expr = base_log + rng.normal(0.0, noise_std, size=n_genes)
                counts = np.maximum(np.expm1(np.clip(log_expr, 0.0, 10.0)) * library_scale, 0.0)
                records.append(
                    {
                        "well_id": f"{plate_id}__CTRL_{cl_idx:02d}_R{rep}__{cl_id}",
                        "plate": plate_id,
                        "sample": f"CTRL_{plate_id}_R{rep}",
                        "cell_line_id": cl_id,
                        "drug": "DMSO_TF",
                        "dose_uM": 0.0,
                        "is_control": True,
                        "n_cells": int(rng.integers(60, 180)),
                        "canonical_smiles": "CS(C)=O",
                        "moa_fine": "vehicle_control",
                    }
                )
                count_rows.append(counts.astype(np.float32))

            # Treated wells (assign a subset of drugs per plate to mimic Tahoe multi-plate design,
            # while keeping full drug coverage across plates)
            for d_idx in range(n_drugs):
                if (d_idx % n_plates) != p_idx:
                    continue
                for dose_uM in doses_uM:
                    dose_factor = float(np.log1p(dose_uM * 2.0)) / float(np.log1p(max(doses_uM) * 2.0))
                    pathway_delta = signal_strength * dose_factor * (raw_p_effect[d_idx] * cell_pathway_sens[cl_idx])
                    gene_delta = pathway_delta @ W_p_to_g
                    for rep in range(n_replicates):
                        log_expr = base_log + gene_delta + rng.normal(0.0, noise_std, size=n_genes)
                        counts = np.maximum(np.expm1(np.clip(log_expr, 0.0, 10.0)) * library_scale, 0.0)
                        records.append(
                            {
                                "well_id": f"{plate_id}__D{d_idx:02d}_C{dose_uM:g}_R{rep}__{cl_id}",
                                "plate": plate_id,
                                "sample": f"S_{plate_id}_D{d_idx:02d}_C{dose_uM:g}_R{rep}",
                                "cell_line_id": cl_id,
                                "drug": drug_names[d_idx],
                                "dose_uM": float(dose_uM),
                                "is_control": False,
                                "n_cells": int(rng.integers(60, 180)),
                                "canonical_smiles": drug_smiles[d_idx],
                                "moa_fine": f"syn_family_{drug_families[d_idx]}",
                            }
                        )
                        count_rows.append(counts.astype(np.float32))

    counts_mat = np.stack(count_rows, axis=0).astype(np.float32)
    meta_df = pd.DataFrame(records)

    np.savez_compressed(out / "counts.npz", counts=counts_mat)
    meta_df.to_parquet(out / "metadata.parquet", index=False)
    save_json(
        {
            "gene_symbols": gene_symbols,
            "ensembl_ids": [f"ENSG_SYN_{i:05d}" for i in range(n_genes)],
            "token_ids": list(range(1, n_genes + 1)),
        },
        out / "genes.json",
    )
    save_json(pathway_to_genes, out / "pathways.json")
    save_json(
        {
            "mode": "synthetic",
            "n_wells_final": int(len(meta_df)),
            "n_control_wells": int(meta_df["is_control"].sum()),
            "n_treated_wells": int((~meta_df["is_control"]).sum()),
            "n_genes": n_genes,
            "n_pathways": n_pathways,
            "n_cell_lines": n_cell_lines,
            "n_drugs_treated": n_drugs,
            "n_plates": n_plates,
            "seed": seed,
        },
        out / "summary.json",
    )
    logger.info(
        "Generated synthetic pseudobulk bundle at %s (wells=%d, genes=%d, pathways=%d).",
        out,
        len(meta_df),
        n_genes,
        n_pathways,
    )
    return out
