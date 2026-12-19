"""Biological pathway GMT loading, overlapping incidence matrices, and matched random controls."""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import requests

logger = logging.getLogger(__name__)

_REACTOME_ZIP_URL = "https://reactome.org/download/current/ReactomePathways.gmt.zip"
_ENRICHR_URLS: dict[str, str] = {
    "reactome": "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=Reactome_2022",
    "go_bp": "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=GO_Biological_Process_2023",
}


def download_pathway_gmt(source: str, cache_dir: str | Path, timeout: int = 60) -> Path:
    """Download and cache a Reactome or GO Biological Process GMT file (or return local path)."""
    src_path = Path(source)
    if src_path.is_file():
        return src_path

    key = source.strip().lower()
    if key not in {"reactome", "go_bp"}:
        raise ValueError(
            f"Unknown pathway_source={source!r}. Expected 'reactome', 'go_bp', or an existing local .gmt path."
        )

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    out_gmt = cache / f"{key}.gmt"
    if out_gmt.is_file() and out_gmt.stat().st_size > 0:
        logger.info("Using cached pathway GMT: %s", out_gmt)
        return out_gmt

    if key == "reactome":
        zip_path = cache / "ReactomePathways.gmt.zip"
        try:
            logger.info("Downloading Reactome GMT from %s ...", _REACTOME_ZIP_URL)
            resp = requests.get(_REACTOME_ZIP_URL, timeout=timeout)
            resp.raise_for_status()
            zip_path.write_bytes(resp.content)
            with zipfile.ZipFile(zip_path, "r") as zf:
                gmt_members = [m for m in zf.namelist() if m.lower().endswith(".gmt")]
                if not gmt_members:
                    raise RuntimeError("No .gmt file found inside ReactomePathways.gmt.zip")
                with zf.open(gmt_members[0]) as src_fh, open(out_gmt, "wb") as dst_fh:
                    dst_fh.write(src_fh.read())
            logger.info("Saved Reactome GMT to %s", out_gmt)
            return out_gmt
        except Exception as exc:
            logger.warning("Direct Reactome download failed (%s); falling back to Enrichr.", exc)

    url = _ENRICHR_URLS[key]
    logger.info("Downloading %s GMT from %s ...", key, url)
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    out_gmt.write_bytes(resp.content)
    logger.info("Saved %s GMT to %s", key, out_gmt)
    return out_gmt


def load_gmt(gmt_path: str | Path) -> dict[str, list[str]]:
    """Parse a standard tab-separated GMT file into {pathway_name: [GENE_SYMBOL, ...]}."""
    pathway_to_genes: dict[str, list[str]] = {}
    with open(gmt_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            name = parts[0].strip()
            if not name:
                continue
            # Strip trailing weight suffixes like ",1.0" if present in Enrichr libraries
            genes: list[str] = []
            seen: set[str] = set()
            for raw_gene in parts[2:]:
                g = raw_gene.split(",")[0].strip().upper()
                if g and g not in seen:
                    seen.add(g)
                    genes.append(g)
            if genes:
                # Handle duplicate pathway names deterministically
                if name in pathway_to_genes:
                    existing = set(pathway_to_genes[name])
                    for g in genes:
                        if g not in existing:
                            pathway_to_genes[name].append(g)
                            existing.add(g)
                else:
                    pathway_to_genes[name] = genes
    return pathway_to_genes


def build_pathway_mask(
    gene_symbols: Sequence[str],
    pathway_to_genes: Mapping[str, Sequence[str]],
    min_genes: int = 8,
    max_genes: int = 200,
    max_pathways: int | None = 300,
    add_residual_bucket: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Build overlapping binary incidence matrix M_bio of shape (P, G), dtype float32.

    Retains pathways whose overlap with `gene_symbols` lies in [min_genes, max_genes].
    If more than `max_pathways` pass, selects deterministically by overlap size (closest to
    median-informative size) and name so runs are reproducible across platforms.
    If `add_residual_bucket=True` and any gene has zero assigned pathways, appends an
    `UNASSIGNED_RESIDUAL` pathway containing those genes so no gene is disconnected.
    """
    gene_to_idx: dict[str, int] = {g.upper(): i for i, g in enumerate(gene_symbols)}
    n_genes = len(gene_symbols)

    candidates: list[tuple[str, list[int]]] = []
    for pname, pgenes in pathway_to_genes.items():
        idxs = sorted({gene_to_idx[g.upper()] for g in pgenes if g.upper() in gene_to_idx})
        if min_genes <= len(idxs) <= max_genes:
            candidates.append((pname, idxs))

    if not candidates:
        raise ValueError(
            f"No pathways matched [min_genes={min_genes}, max_genes={max_genes}] "
            f"over {n_genes} genes. Check gene symbol casing or lower min_genes."
        )

    # Sort deterministically: prefer moderately sized informative pathways, then larger overlap, then name
    target_size = min(max(min_genes * 3, 25), max_genes)
    candidates.sort(key=lambda item: (abs(len(item[1]) - target_size), -len(item[1]), item[0]))
    if max_pathways is not None and len(candidates) > max_pathways:
        candidates = candidates[:max_pathways]
    candidates.sort(key=lambda item: item[0])

    n_pathways = len(candidates)
    rows: list[np.ndarray] = []
    names: list[str] = []
    gene_covered = np.zeros(n_genes, dtype=bool)

    for pname, idxs in candidates:
        row = np.zeros(n_genes, dtype=np.float32)
        row[idxs] = 1.0
        rows.append(row)
        names.append(pname)
        gene_covered[idxs] = True

    if add_residual_bucket and not np.all(gene_covered):
        unassigned = np.where(~gene_covered)[0]
        row = np.zeros(n_genes, dtype=np.float32)
        row[unassigned] = 1.0
        rows.append(row)
        names.append("UNASSIGNED_RESIDUAL")

    mask = np.stack(rows, axis=0).astype(np.float32)
    avg_membership = float(mask.sum(axis=0).mean())
    frac_multi = float((mask.sum(axis=0) > 1).mean())
    logger.info(
        "Built pathway mask M_bio: shape=(%d, %d), density=%.4f, "
        "covered_genes=%d/%d, mean_pathways_per_gene=%.2f, overlapping_gene_frac=%.3f",
        mask.shape[0],
        mask.shape[1],
        float(mask.mean()),
        int((mask.sum(axis=0) > 0).sum()),
        n_genes,
        avg_membership,
        frac_multi,
    )
    return mask, names


def build_random_matched_mask(
    M_bio: np.ndarray,
    seed: int = 1000,
    mode: str = "gene_permutation",
) -> np.ndarray:
    """Construct a matched random hierarchy mask with identical shape and sparsity.

    Modes:
        - "gene_permutation": permutes the gene columns of M_bio. Preserves exact pathway sizes
          (row sums), exact gene degree distribution (column sums), and exact pairwise pathway
          overlap structure (M @ M^T spectrum) while destroying biological grouping.
        - "size_matched": independently samples genes without replacement per pathway preserving
          exact row sums only.
    """
    if M_bio.ndim != 2:
        raise ValueError(f"M_bio must be 2D (P, G), got shape {M_bio.shape}")

    rng = np.random.default_rng(seed)
    n_pathways, n_genes = M_bio.shape

    if mode == "gene_permutation":
        if n_genes <= 1:
            return M_bio.copy().astype(np.float32)
        perm = rng.permutation(n_genes)
        # Ensure non-identity permutation
        if np.array_equal(perm, np.arange(n_genes)):
            perm = np.roll(perm, 1)
        M_rand = M_bio[:, perm].astype(np.float32, copy=True)
        return M_rand

    if mode == "size_matched":
        M_rand = np.zeros_like(M_bio, dtype=np.float32)
        row_sizes = M_bio.sum(axis=1).astype(int)
        for p_idx in range(n_pathways):
            k = int(row_sizes[p_idx])
            if k > 0:
                chosen = rng.choice(n_genes, size=k, replace=False)
                M_rand[p_idx, chosen] = 1.0
        return M_rand

    raise ValueError(f"Unknown random mask mode: {mode!r}")


def normalize_incidence_rows(M: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Row-normalize incidence matrix M (P, G) so each pathway sums to 1 (gene -> pathway)."""
    denom = np.maximum(M.sum(axis=1, keepdims=True), eps)
    return (M / denom).astype(np.float32)


def normalize_incidence_cols(M: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Column-normalize incidence matrix M (P, G) so each gene sums to 1 (pathway -> gene)."""
    denom = np.maximum(M.sum(axis=0, keepdims=True), eps)
    return (M / denom).astype(np.float32)
