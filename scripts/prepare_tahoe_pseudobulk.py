#!/usr/bin/env python3
"""Prepare a cached Tahoe-100M well-level pseudobulk bundle and pathway GMT file."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from bio_hjepa.data.pathways import download_pathway_gmt
from bio_hjepa.data.tahoe_pseudobulk import build_tahoe_pseudobulk
from bio_hjepa.utils.io import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream a subset of tahoebio/Tahoe-100M and cache well-level pseudobulk profiles."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/exp1_tahoe_subset.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Override data.bundle_dir.")
    parser.add_argument("--pathway-cache-dir", type=str, default=None, help="Override data.pathway_cache_dir.")
    parser.add_argument("--plates", nargs="+", default=None, help="Override plate list (e.g. plate1 plate2).")
    parser.add_argument("--min-cells", type=int, default=None, help="Override min_cells_per_well.")
    parser.add_argument("--max-cell-lines", type=int, default=None, help="Optional cap on cell lines.")
    parser.add_argument("--max-drugs", type=int, default=None, help="Optional cap on treated drugs.")
    parser.add_argument("--max-cells", type=int, default=None, help="Optional cap on kept streamed cells.")
    parser.add_argument("--data-files", nargs="+", default=None, help="Optional HF parquet shard globs/paths.")
    parser.add_argument("--skip-pathways", action="store_true", help="Skip downloading the pathway GMT.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    cfg = load_yaml(args.config)
    data_cfg = cfg.get("data", {})

    output_dir = Path(args.output_dir or data_cfg.get("bundle_dir", "data/tahoe_pseudobulk_p1_p4"))
    plates = args.plates if args.plates is not None else data_cfg.get("plates", ["plate1", "plate2", "plate3", "plate4"])
    min_cells = args.min_cells if args.min_cells is not None else int(data_cfg.get("min_cells_per_well", 25))
    max_cell_lines = args.max_cell_lines if args.max_cell_lines is not None else data_cfg.get("max_cell_lines")
    max_drugs = args.max_drugs if args.max_drugs is not None else data_cfg.get("max_drugs")
    max_cells = args.max_cells if args.max_cells is not None else data_cfg.get("max_cells")
    data_files = args.data_files if args.data_files is not None else data_cfg.get("data_files")

    if not args.skip_pathways:
        gmt_override = data_cfg.get("gmt_path")
        pathway_src = gmt_override or data_cfg.get("pathway_source", "reactome")
        if str(pathway_src).lower() != "synthetic":
            cache_dir = args.pathway_cache_dir or data_cfg.get("pathway_cache_dir", "data/pathways")
            gmt_path = download_pathway_gmt(pathway_src, cache_dir=cache_dir)
            logging.info("Pathway GMT ready: %s", gmt_path)

    build_tahoe_pseudobulk(
        output_dir=output_dir,
        plates=plates,
        min_cells_per_well=min_cells,
        max_cell_lines=max_cell_lines,
        max_drugs=max_drugs,
        max_cells=max_cells,
        data_files=data_files,
    )


if __name__ == "__main__":
    main()
