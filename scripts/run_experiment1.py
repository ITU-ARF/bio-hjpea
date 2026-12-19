#!/usr/bin/env python3
"""Run Experiment 1: Controlled comparison of Bio-HJEPA vs matched random/flat hierarchies and baselines."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from bio_hjepa.data.chemistry import featurize_drugs
from bio_hjepa.data.dataset import PerturbationDataset
from bio_hjepa.data.pathways import (
    build_pathway_mask,
    build_random_matched_mask,
    download_pathway_gmt,
    load_gmt,
    normalize_incidence_rows,
)
from bio_hjepa.data.splits import (
    SplitPreprocessor,
    make_ood_splits,
    pair_treated_with_controls,
)
from bio_hjepa.data.synthetic import generate_synthetic_bundle
from bio_hjepa.data.tahoe_pseudobulk import load_pseudobulk_bundle
from bio_hjepa.evaluation.metrics import aggregate_multiseed_results, evaluate_predictions
from bio_hjepa.models.baselines import (
    ActionMLPBaseline,
    CellLineMeanEffectBaseline,
    GlobalMeanEffectBaseline,
    NoChangeBaseline,
    RidgeDeltaBaseline,
    compute_matched_mlp_hidden_dim,
)
from bio_hjepa.models.bio_hjepa import BioHJEPA
from bio_hjepa.models.flat_jepa import FlatJEPA, compute_matched_flat_hidden_dim
from bio_hjepa.training.trainer import resolve_device, train_neural_model
from bio_hjepa.utils.io import count_parameters, ensure_dir, load_json, load_yaml, save_json
from bio_hjepa.utils.seeding import set_seed

logger = logging.getLogger(__name__)

_BIO_HJEPA_VARIANTS = {
    "bio_hjepa",
    "random_hjepa",
    "bio_hjepa_no_cons",
    "bio_hjepa_no_eff",
    "bio_hjepa_no_reg",
    "bio_hjepa_2level",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Bio-HJEPA Experiment 1.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--output-dir", type=str, default="results/exp1", help="Output directory for results.")
    parser.add_argument("--bundle-dir", type=str, default=None, help="Override data.bundle_dir.")
    parser.add_argument("--pathway-cache-dir", type=str, default=None, help="Override data.pathway_cache_dir.")
    parser.add_argument("--models", nargs="+", default=None, help="Optional subset of model names to run.")
    parser.add_argument("--splits", nargs="+", default=None, help="Optional subset of split regimes to run.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Optional list of random seeds.")
    parser.add_argument("--device", type=str, default=None, help="Override device: auto | cuda | cpu.")
    parser.add_argument("--resume", action="store_true", help="Skip (split, model, seed) runs with existing metrics.json.")
    return parser.parse_args()


def _build_bio_hjepa(
    model_name: str,
    n_genes: int,
    fp_dim: int,
    M_bio: np.ndarray,
    M_rand: np.ndarray,
    model_hp: dict[str, Any],
    loss_cfg: dict[str, Any],
) -> tuple[BioHJEPA, bool]:
    """Instantiate BioHJEPA (or ablation variant). Returns (model, use_posthoc_readout)."""
    mask = M_rand if model_name == "random_hjepa" else M_bio
    hierarchy_mode = "random" if model_name == "random_hjepa" else "biological"
    num_levels = 2 if model_name == "bio_hjepa_2level" else 3

    lambda_cons = 0.0 if model_name == "bio_hjepa_no_cons" else float(loss_cfg.get("lambda_cons", 0.5))
    lambda_reg = 0.0 if model_name == "bio_hjepa_no_reg" else float(loss_cfg.get("lambda_reg", 0.1))
    lambda_eff = 0.0 if model_name == "bio_hjepa_no_eff" else float(loss_cfg.get("lambda_eff", 1.0))

    model = BioHJEPA(
        n_genes=n_genes,
        fp_dim=fp_dim,
        M_mask=mask,
        d_g=int(model_hp.get("d_g", 16)),
        d_p=int(model_hp.get("d_p", 64)),
        d_c=int(model_hp.get("d_c", 128)),
        action_dim=int(model_hp.get("action_dim", 64)),
        action_hidden_dim=int(model_hp.get("action_hidden_dim", 128)),
        dropout=float(model_hp.get("dropout", 0.1)),
        num_levels=num_levels,
        use_top_down=bool(model_hp.get("use_top_down", True)),
        w_pred_g=float(loss_cfg.get("w_pred_g", 1.0)),
        w_pred_p=float(loss_cfg.get("w_pred_p", 1.0)),
        w_pred_c=float(loss_cfg.get("w_pred_c", 1.0)),
        delta_pred_weight=float(loss_cfg.get("delta_pred_weight", 1.0)),
        lambda_cons=lambda_cons,
        lambda_reg=lambda_reg,
        lambda_eff=lambda_eff,
        vicreg_var_weight=float(loss_cfg.get("vicreg_var_weight", 1.0)),
        vicreg_cov_weight=float(loss_cfg.get("vicreg_cov_weight", 0.04)),
        effect_pearson_weight=float(loss_cfg.get("effect_pearson_weight", 0.5)),
        hierarchy_mode=hierarchy_mode,
    )
    use_posthoc_readout = lambda_eff == 0.0
    return model, use_posthoc_readout


def _make_loader(ds: PerturbationDataset, batch_size: int, shuffle: bool, num_workers: int, pin_memory: bool) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    cfg = load_yaml(args.config)

    data_cfg = cfg.get("data", {})
    prep_cfg = cfg.get("preprocessing", {})
    split_cfg = cfg.get("splits", {})
    model_hp = cfg.get("model_hparams", {})
    loss_cfg = cfg.get("loss", {})
    train_cfg = cfg.get("training", {})
    eval_cfg = cfg.get("evaluation", {})

    out_dir = ensure_dir(args.output_dir)
    save_json(cfg, out_dir / "resolved_config.json")

    device = resolve_device(args.device or str(train_cfg.get("device", "auto")))
    logger.info("Running Experiment 1 on device=%s, output_dir=%s", device, out_dir)

    regimes = args.splits if args.splits is not None else list(split_cfg.get("regimes", ["unseen_drug", "unseen_cell_line", "unseen_combo"]))
    model_names = args.models if args.models is not None else list(cfg.get("models", []))
    seeds = args.seeds if args.seeds is not None else [int(s) for s in cfg.get("seeds", [0])]

    # --- 1. Load or generate pseudobulk bundle ---
    bundle_dir = Path(args.bundle_dir or data_cfg.get("bundle_dir", "data/tahoe_pseudobulk_p1_p4"))
    mode = str(data_cfg.get("mode", "tahoe")).lower()
    if mode == "synthetic":
        syn_cfg = data_cfg.get("synthetic", {})
        if not (bundle_dir / "counts.npz").is_file():
            generate_synthetic_bundle(
                output_dir=bundle_dir,
                n_genes=int(syn_cfg.get("n_genes", 160)),
                n_pathways=int(syn_cfg.get("n_pathways", 24)),
                n_cell_lines=int(syn_cfg.get("n_cell_lines", 10)),
                n_drugs=int(syn_cfg.get("n_drugs", 24)),
                n_plates=int(syn_cfg.get("n_plates", 2)),
                n_replicates=int(syn_cfg.get("n_replicates", 2)),
                doses_uM=syn_cfg.get("doses_uM", [0.05, 0.5, 5.0]),
                mean_genes_per_pathway=int(syn_cfg.get("mean_genes_per_pathway", 16)),
                signal_strength=float(syn_cfg.get("signal_strength", 1.6)),
                noise_std=float(syn_cfg.get("noise_std", 0.15)),
                plate_effect_std=float(syn_cfg.get("plate_effect_std", 0.12)),
                seed=int(syn_cfg.get("seed", 123)),
                fp_bits=int(prep_cfg.get("fp_bits", 256)),
            )

    counts_raw, metadata, gene_symbols, bundle_pathways = load_pseudobulk_bundle(bundle_dir)

    # --- 2. Load pathway gene sets ---
    if bundle_pathways is not None and str(data_cfg.get("pathway_source", "")).lower() == "synthetic":
        pathway_to_genes = bundle_pathways
        logger.info("Loaded %d synthetic ground-truth pathways from bundle.", len(pathway_to_genes))
    else:
        gmt_override = data_cfg.get("gmt_path")
        pathway_src = gmt_override or data_cfg.get("pathway_source", "reactome")
        pathway_cache_dir = args.pathway_cache_dir or data_cfg.get("pathway_cache_dir", "data/pathways")
        gmt_path = download_pathway_gmt(pathway_src, cache_dir=pathway_cache_dir)
        pathway_to_genes = load_gmt(gmt_path)
        logger.info("Loaded %d pathways from %s.", len(pathway_to_genes), gmt_path)

    pathway_gene_set = {g.upper() for genes in pathway_to_genes.values() for g in genes}

    # --- 3. Pair treated wells with plate/cell-line-matched DMSO controls ---
    paired = pair_treated_with_controls(counts_raw=counts_raw, metadata=metadata)
    paired_meta = paired.meta
    dose_all = paired_meta["dose_uM"].to_numpy(dtype=np.float32)

    # --- 4. Chemical featurization (Morgan fingerprints + Murcko scaffolds) ---
    smiles_map: dict[str, str | None] = {}
    for row in paired_meta[["drug", "canonical_smiles"]].drop_duplicates("drug").itertuples(index=False):
        smi_val = row.canonical_smiles
        smiles_map[str(row.drug)] = str(smi_val) if smi_val is not None else None

    fp_bits = int(prep_cfg.get("fp_bits", 1024))
    fp_radius = int(prep_cfg.get("fp_radius", 2))
    drug_to_fp, drug_to_scaffold = featurize_drugs(
        drug_names=paired_meta["drug"].astype(str).tolist(),
        smiles_map=smiles_map,
        n_bits=fp_bits,
        radius=fp_radius,
    )
    fps_all = np.stack([drug_to_fp[str(d)] for d in paired_meta["drug"]], axis=0).astype(np.float32)

    # --- 5. Run (regime, seed, model) grid ---
    all_run_records: list[dict[str, Any]] = []
    top_ks = tuple(int(k) for k in eval_cfg.get("top_ks", [20, 50, 100]))
    n_bootstrap = int(eval_cfg.get("n_bootstrap", 500))
    bootstrap_seed = int(eval_cfg.get("bootstrap_seed", 42))
    batch_size = int(train_cfg.get("batch_size", 64))
    num_workers = int(train_cfg.get("num_workers", 0))
    pin_memory = device.type == "cuda"
    use_amp = bool(train_cfg.get("use_amp", True))
    match_capacity = bool(model_hp.get("match_capacity", True))
    augment_control = bool(prep_cfg.get("control_augmentation", False))

    for regime in regimes:
        for seed in seeds:
            set_seed(seed)
            split_dir = ensure_dir(out_dir / regime / f"seed_{seed}")

            split_idxs, split_report = make_ood_splits(
                paired_meta=paired_meta,
                drug_to_scaffold=drug_to_scaffold,
                split_regime=regime,
                seed=seed,
                val_frac=float(split_cfg.get("val_frac", 0.15)),
                test_frac=float(split_cfg.get("test_frac", 0.15)),
            )
            save_json(split_report, split_dir / "split_report.json")
            eval_group_col = split_report["eval_group_col"]

            tr_idx = split_idxs["train"]
            va_idx = split_idxs["val"]
            te_idx = split_idxs["test"]

            # Training-only HVG selection & standardization (ZERO leakage)
            preprocessor = SplitPreprocessor(
                n_hvgs=int(prep_cfg.get("n_hvgs", 2000)),
                restrict_to_pathway_genes=bool(prep_cfg.get("restrict_to_pathway_genes", True)),
            )
            preprocessor.fit(
                x_ctrl_train=paired.x_ctrl_log1p[tr_idx],
                x_treat_train=paired.x_treat_log1p[tr_idx],
                dose_train_uM=dose_all[tr_idx],
                gene_symbols=gene_symbols,
                pathway_gene_set=pathway_gene_set,
            )

            tr_data = preprocessor.transform_arrays(paired.x_ctrl_log1p[tr_idx], paired.x_treat_log1p[tr_idx], dose_all[tr_idx])
            va_data = preprocessor.transform_arrays(paired.x_ctrl_log1p[va_idx], paired.x_treat_log1p[va_idx], dose_all[va_idx])
            te_data = preprocessor.transform_arrays(paired.x_ctrl_log1p[te_idx], paired.x_treat_log1p[te_idx], dose_all[te_idx])

            # Note: zero-leakage split check — all preprocessing (HVG + scalers) fit strictly on tr_idx.
            sel_genes = preprocessor.selected_gene_symbols
            n_genes = len(sel_genes)

            # Build biological hierarchy mask and exact matched random control mask
            M_bio, pathway_names = build_pathway_mask(
                gene_symbols=sel_genes,
                pathway_to_genes=pathway_to_genes,
                min_genes=int(prep_cfg.get("min_pathway_genes", 8)),
                max_genes=int(prep_cfg.get("max_pathway_genes", 200)),
                max_pathways=prep_cfg.get("max_pathways", 300),
                add_residual_bucket=bool(prep_cfg.get("add_residual_bucket", True)),
            )
            rand_seed = seed + int(prep_cfg.get("random_mask_seed_offset", 1000))
            rand_mode = str(prep_cfg.get("random_mask_mode", "gene_permutation"))
            M_rand = build_random_matched_mask(M_bio, seed=rand_seed, mode=rand_mode)
            M_bio_norm = normalize_incidence_rows(M_bio)

            save_json(
                {
                    "n_genes": n_genes,
                    "n_pathways": int(M_bio.shape[0]),
                    "pathway_mask_density": float(M_bio.mean()),
                    "random_mask_mode": rand_mode,
                    "random_mask_seed": rand_seed,
                    "exact_row_sum_match": bool(np.array_equal(M_bio.sum(axis=1), M_rand.sum(axis=1))),
                    "exact_col_sum_match": bool(
                        np.array_equal(np.sort(M_bio.sum(axis=0)), np.sort(M_rand.sum(axis=0)))
                    ),
                },
                split_dir / "hierarchy_info.json",
            )

            # Precompute control pool normalized vectors for optional training augmentation
            ctrl_keys_tr = list(
                zip(
                    paired_meta.iloc[tr_idx]["ctrl_key_plate"].tolist(),
                    paired_meta.iloc[tr_idx]["ctrl_key_cl"].tolist(),
                )
            )
            ctrl_pool_norm: dict[tuple[str, str], np.ndarray] | None = None
            if augment_control and preprocessor.selected_gene_indices is not None:
                sel_idx = preprocessor.selected_gene_indices
                ctrl_pool_norm = {
                    k: ((mat[:, sel_idx] - preprocessor.ctrl_mean) / preprocessor.ctrl_std).astype(np.float32)
                    for k, mat in paired.ctrl_pool_log1p.items()
                }

            train_ds = PerturbationDataset(
                x_ctrl_norm=tr_data["x_ctrl_norm"],
                x_treat_norm=tr_data["x_treat_norm"],
                x_ctrl_raw=tr_data["x_ctrl_raw"],
                delta_raw=tr_data["delta_raw"],
                drug_fps=fps_all[tr_idx],
                log_dose_norm=tr_data["log_dose_norm"],
                ctrl_keys=ctrl_keys_tr,
                ctrl_pool_norm=ctrl_pool_norm,
                augment_control=augment_control,
                seed=seed,
            )
            train_eval_ds = PerturbationDataset(
                x_ctrl_norm=tr_data["x_ctrl_norm"],
                x_treat_norm=tr_data["x_treat_norm"],
                x_ctrl_raw=tr_data["x_ctrl_raw"],
                delta_raw=tr_data["delta_raw"],
                drug_fps=fps_all[tr_idx],
                log_dose_norm=tr_data["log_dose_norm"],
            )
            val_ds = PerturbationDataset(
                x_ctrl_norm=va_data["x_ctrl_norm"],
                x_treat_norm=va_data["x_treat_norm"],
                x_ctrl_raw=va_data["x_ctrl_raw"],
                delta_raw=va_data["delta_raw"],
                drug_fps=fps_all[va_idx],
                log_dose_norm=va_data["log_dose_norm"],
            )
            test_ds = PerturbationDataset(
                x_ctrl_norm=te_data["x_ctrl_norm"],
                x_treat_norm=te_data["x_treat_norm"],
                x_ctrl_raw=te_data["x_ctrl_raw"],
                delta_raw=te_data["delta_raw"],
                drug_fps=fps_all[te_idx],
                log_dose_norm=te_data["log_dose_norm"],
            )

            train_meta_df = paired_meta.iloc[tr_idx].reset_index(drop=True)
            test_meta_df = paired_meta.iloc[te_idx].reset_index(drop=True)

            # Reference Bio-HJEPA parameter count for capacity matching
            ref_bio, _ = _build_bio_hjepa("bio_hjepa", n_genes, fp_bits, M_bio, M_rand, model_hp, loss_cfg)
            bio_param_count = count_parameters(ref_bio, trainable_only=True)
            del ref_bio

            flat_hidden_dim = (
                compute_matched_flat_hidden_dim(
                    target_params=bio_param_count,
                    n_genes=n_genes,
                    fp_dim=fp_bits,
                    action_dim=int(model_hp.get("action_dim", 64)),
                    action_hidden_dim=int(model_hp.get("action_hidden_dim", 128)),
                    z_dim=int(model_hp.get("d_c", 128)),
                )
                if match_capacity
                else int(model_hp.get("flat_hidden_dim", 256))
            )
            mlp_hidden_dim = (
                compute_matched_mlp_hidden_dim(
                    target_params=bio_param_count,
                    n_genes=n_genes,
                    fp_dim=fp_bits,
                )
                if match_capacity
                else int(model_hp.get("mlp_hidden_dim", 256))
            )
            logger.info(
                "[%s | seed=%d] genes=%d pathways=%d wells(tr/va/te)=%d/%d/%d | ref_bio_params=%d flat_h=%d mlp_h=%d",
                regime,
                seed,
                n_genes,
                M_bio.shape[0],
                len(tr_idx),
                len(va_idx),
                len(te_idx),
                bio_param_count,
                flat_hidden_dim,
                mlp_hidden_dim,
            )

            for model_name in model_names:
                run_dir = ensure_dir(split_dir / model_name)
                metrics_path = run_dir / "metrics.json"
                if args.resume and metrics_path.is_file():
                    logger.info("Skipping completed run (resume): %s / seed_%d / %s", regime, seed, model_name)
                    all_run_records.append(load_json(metrics_path))
                    continue

                set_seed(seed)
                t0 = time.perf_counter()
                extra_info: dict[str, Any] = {}
                n_params = 0

                if model_name == "no_change":
                    m = NoChangeBaseline().fit(tr_data["delta_raw"])
                    delta_pred = m.predict(len(te_idx))
                    delta_true = te_data["delta_raw"]
                    n_params = m.n_params

                elif model_name == "global_mean":
                    m = GlobalMeanEffectBaseline().fit(tr_data["delta_raw"])
                    delta_pred = m.predict(len(te_idx))
                    delta_true = te_data["delta_raw"]
                    n_params = m.n_params

                elif model_name == "cell_mean":
                    m = CellLineMeanEffectBaseline().fit(
                        tr_data["delta_raw"], train_meta_df["cell_line_id"].tolist()
                    )
                    delta_pred = m.predict(test_meta_df["cell_line_id"].tolist())
                    delta_true = te_data["delta_raw"]
                    n_params = m.n_params

                elif model_name == "ridge":
                    alphas = train_cfg.get("ridge_alphas", [0.1, 1.0, 10.0, 100.0, 1000.0])
                    m = RidgeDeltaBaseline(alphas=alphas).fit(
                        tr_data["x_ctrl_norm"],
                        fps_all[tr_idx],
                        tr_data["log_dose_norm"],
                        tr_data["delta_raw"],
                        va_data["x_ctrl_norm"],
                        fps_all[va_idx],
                        va_data["log_dose_norm"],
                        va_data["delta_raw"],
                    )
                    delta_pred = m.predict(te_data["x_ctrl_norm"], fps_all[te_idx], te_data["log_dose_norm"])
                    delta_true = te_data["delta_raw"]
                    n_params = m.n_params
                    extra_info["ridge_alpha"] = m.best_alpha

                elif model_name == "action_mlp":
                    model = ActionMLPBaseline(
                        n_genes=n_genes,
                        fp_dim=fp_bits,
                        hidden_dim=mlp_hidden_dim,
                        dropout=float(model_hp.get("dropout", 0.1)),
                        effect_pearson_weight=float(loss_cfg.get("effect_pearson_weight", 0.5)),
                    )
                    n_params = count_parameters(model, trainable_only=True)
                    tr_loader = _make_loader(train_ds, batch_size, True, num_workers, pin_memory)
                    va_loader = _make_loader(val_ds, batch_size, False, num_workers, pin_memory)
                    te_loader = _make_loader(test_ds, batch_size, False, num_workers, pin_memory)
                    fit_out = train_neural_model(
                        model=model,
                        train_loader=tr_loader,
                        val_loader=va_loader,
                        train_cfg=train_cfg,
                        device=device,
                        is_jepa=False,
                        use_posthoc_readout=False,
                    )
                    delta_pred, delta_true = fit_out["predict_fn"](te_loader)
                    save_json(fit_out["history"], run_dir / "history.json")
                    extra_info["best_epoch"] = fit_out["best_epoch"]
                    extra_info["hidden_dim"] = mlp_hidden_dim

                elif model_name == "flat_jepa":
                    model = FlatJEPA(
                        n_genes=n_genes,
                        fp_dim=fp_bits,
                        hidden_dim=flat_hidden_dim,
                        z_dim=int(model_hp.get("d_c", 128)),
                        action_dim=int(model_hp.get("action_dim", 64)),
                        action_hidden_dim=int(model_hp.get("action_hidden_dim", 128)),
                        dropout=float(model_hp.get("dropout", 0.1)),
                        delta_pred_weight=float(loss_cfg.get("delta_pred_weight", 1.0)),
                        lambda_reg=float(loss_cfg.get("lambda_reg", 0.1)),
                        lambda_eff=float(loss_cfg.get("lambda_eff", 1.0)),
                        vicreg_var_weight=float(loss_cfg.get("vicreg_var_weight", 1.0)),
                        vicreg_cov_weight=float(loss_cfg.get("vicreg_cov_weight", 0.04)),
                        effect_pearson_weight=float(loss_cfg.get("effect_pearson_weight", 0.5)),
                    )
                    n_params = count_parameters(model, trainable_only=True)
                    tr_loader = _make_loader(train_ds, batch_size, True, num_workers, pin_memory)
                    va_loader = _make_loader(val_ds, batch_size, False, num_workers, pin_memory)
                    te_loader = _make_loader(test_ds, batch_size, False, num_workers, pin_memory)
                    fit_out = train_neural_model(
                        model=model,
                        train_loader=tr_loader,
                        val_loader=va_loader,
                        train_cfg=train_cfg,
                        device=device,
                        is_jepa=True,
                        use_posthoc_readout=False,
                    )
                    delta_pred, delta_true = fit_out["predict_fn"](te_loader)
                    save_json(fit_out["history"], run_dir / "history.json")
                    extra_info["best_epoch"] = fit_out["best_epoch"]
                    extra_info["hidden_dim"] = flat_hidden_dim

                elif model_name in _BIO_HJEPA_VARIANTS:
                    model, use_posthoc = _build_bio_hjepa(
                        model_name=model_name,
                        n_genes=n_genes,
                        fp_dim=fp_bits,
                        M_bio=M_bio,
                        M_rand=M_rand,
                        model_hp=model_hp,
                        loss_cfg=loss_cfg,
                    )
                    n_params = count_parameters(model, trainable_only=True)
                    tr_loader = _make_loader(train_ds, batch_size, True, num_workers, pin_memory)
                    tr_eval_loader = (
                        _make_loader(train_eval_ds, batch_size, False, num_workers, pin_memory)
                        if use_posthoc
                        else None
                    )
                    va_loader = _make_loader(val_ds, batch_size, False, num_workers, pin_memory)
                    te_loader = _make_loader(test_ds, batch_size, False, num_workers, pin_memory)
                    fit_out = train_neural_model(
                        model=model,
                        train_loader=tr_loader,
                        val_loader=va_loader,
                        train_cfg=train_cfg,
                        device=device,
                        is_jepa=True,
                        use_posthoc_readout=use_posthoc,
                        train_eval_loader=tr_eval_loader,
                    )
                    delta_pred, delta_true = fit_out["predict_fn"](te_loader)
                    save_json(fit_out["history"], run_dir / "history.json")
                    extra_info["best_epoch"] = fit_out["best_epoch"]
                    extra_info["use_posthoc_readout"] = use_posthoc
                    extra_info["posthoc_ridge_alpha"] = fit_out["posthoc_ridge_alpha"]

                else:
                    raise ValueError(f"Unknown model_name={model_name!r}")

                eval_out = evaluate_predictions(
                    delta_pred=delta_pred,
                    delta_true=delta_true,
                    meta_df=test_meta_df,
                    M_bio_norm=M_bio_norm,
                    group_col=eval_group_col,
                    top_ks=top_ks,
                    n_bootstrap=n_bootstrap,
                    seed=bootstrap_seed + seed,
                )
                elapsed = time.perf_counter() - t0

                record = {
                    "split_regime": regime,
                    "model_name": model_name,
                    "seed": int(seed),
                    "n_params": int(n_params),
                    "elapsed_sec": round(elapsed, 3),
                    "group_col": eval_out["group_col"],
                    "n_test_samples": eval_out["n_test_samples"],
                    "summary": eval_out["summary"],
                    "bootstrap_cis": eval_out["bootstrap_cis"],
                    **extra_info,
                }
                save_json(record, metrics_path)
                if not eval_out["per_drug"].empty:
                    eval_out["per_drug"].to_csv(run_dir / "per_drug.csv", index=False)
                if not eval_out["per_cell_line"].empty:
                    eval_out["per_cell_line"].to_csv(run_dir / "per_cell_line.csv", index=False)

                all_run_records.append(record)
                logger.info(
                    "  %-20s | params=%9d | r=%.4f | pw_r=%.4f | mse=%.4f | mrr=%.4f | %.1fs",
                    model_name,
                    n_params,
                    eval_out["summary"]["delta_pearson_r"],
                    eval_out["summary"].get("pathway_pearson_r", float("nan")),
                    eval_out["summary"]["delta_mse"],
                    eval_out["summary"]["retrieval_mrr"],
                    elapsed,
                )

    # --- 6. Aggregate multi-seed summary ---
    agg_df, md_report = aggregate_multiseed_results(all_run_records)
    agg_df.to_csv(out_dir / "summary_multiseed.csv", index=False)
    (out_dir / "summary_multiseed.md").write_text(md_report, encoding="utf-8")
    logger.info("Saved aggregated summary to %s and %s", out_dir / "summary_multiseed.csv", out_dir / "summary_multiseed.md")
    print("\n" + md_report)


if __name__ == "__main__":
    main()
