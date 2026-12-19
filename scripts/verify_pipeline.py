#!/usr/bin/env python3
"""Fast self-contained verification suite for the Bio-HJEPA Experiment 1 pipeline."""

from __future__ import annotations

import logging
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from bio_hjepa.data.chemistry import featurize_drugs, parse_drugname_drugconc
from bio_hjepa.data.pathways import build_pathway_mask, build_random_matched_mask
from bio_hjepa.data.splits import SplitPreprocessor, make_ood_splits, pair_treated_with_controls
from bio_hjepa.data.synthetic import generate_synthetic_bundle
from bio_hjepa.data.tahoe_pseudobulk import load_pseudobulk_bundle
from bio_hjepa.models.baselines import ActionMLPBaseline, compute_matched_mlp_hidden_dim
from bio_hjepa.models.bio_hjepa import BioHJEPA
from bio_hjepa.models.flat_jepa import FlatJEPA, compute_matched_flat_hidden_dim
from bio_hjepa.utils.io import count_parameters
from bio_hjepa.utils.seeding import set_seed


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    set_seed(0)

    print("[1/6] Checking Tahoe drug/dose parser ...")
    d, dose, single = parse_drugname_drugconc("[('8-Hydroxyquinoline', 50.0, 'nM')]")
    assert d == "8-Hydroxyquinoline" and abs(dose - 0.05) < 1e-9 and single is True
    d2, dose2, single2 = parse_drugname_drugconc("[('DMSO_TF', 0.0, 'uM')]")
    assert d2 == "DMSO_TF" and dose2 == 0.0 and single2 is True
    _, _, single3 = parse_drugname_drugconc("[('A', 1.0, 'uM'), ('B', 2.0, 'uM')]")
    assert single3 is False

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        print("[2/6] Generating synthetic pseudobulk bundle & testing RDKit featurization ...")
        bdir = tmp_path / "syn_bundle"
        generate_synthetic_bundle(bdir, n_genes=120, n_pathways=20, n_cell_lines=8, n_drugs=16, n_plates=2, n_replicates=2, fp_bits=128)
        counts, meta, genes, p2g = load_pseudobulk_bundle(bdir)
        assert p2g is not None
        paired = pair_treated_with_controls(counts, meta)
        smi_map = dict(zip(paired.meta["drug"], paired.meta["canonical_smiles"]))
        fps, scafs = featurize_drugs(paired.meta["drug"].tolist(), smi_map, n_bits=128, radius=2)
        assert len(fps) == 16 and len(scafs) == 16

        print("[3/6] Checking zero-leakage assertions across all 3 OOD split regimes ...")
        for regime in ("unseen_drug", "unseen_cell_line", "unseen_combo"):
            idxs, report = make_ood_splits(paired.meta, scafs, split_regime=regime, seed=0, val_frac=0.2, test_frac=0.2)
            assert len(set(idxs["train"]) & set(idxs["val"])) == 0
            assert len(set(idxs["train"]) & set(idxs["test"])) == 0
            assert len(set(idxs["val"]) & set(idxs["test"])) == 0
            if regime == "unseen_drug":
                assert report["overlap_train_test"]["drugs"] == 0
                assert report["overlap_train_test"]["scaffolds"] == 0
            elif regime == "unseen_cell_line":
                assert report["overlap_train_test"]["cell_lines"] == 0
            elif regime == "unseen_combo":
                assert report["overlap_train_test"]["combos"] == 0
            assert report["untreated_controls_available_for_heldout_contexts"] is True

        print("[4/6] Checking biological vs random mask exact isomorphism ...")
        prep = SplitPreprocessor(n_hvgs=120, restrict_to_pathway_genes=False)
        tr_idx = idxs["train"]
        prep.fit(
            paired.x_ctrl_log1p[tr_idx],
            paired.x_treat_log1p[tr_idx],
            paired.meta["dose_uM"].to_numpy(dtype=np.float32)[tr_idx],
            genes,
        )
        M_bio, _ = build_pathway_mask(prep.selected_gene_symbols, p2g, min_genes=4, max_genes=80, max_pathways=32)
        M_rand = build_random_matched_mask(M_bio, seed=1000, mode="gene_permutation")
        assert M_bio.shape == M_rand.shape
        assert not np.array_equal(M_bio, M_rand)
        assert np.array_equal(M_bio.sum(axis=1), M_rand.sum(axis=1)), "Pathway sizes must match exactly"
        assert np.array_equal(np.sort(M_bio.sum(axis=0)), np.sort(M_rand.sum(axis=0))), "Gene degree dist must match"

        # Check exact overlap matrix eigenvalue spectrum preservation under column permutation
        eig_bio = np.sort(np.linalg.eigvalsh(M_bio @ M_bio.T))
        eig_rand = np.sort(np.linalg.eigvalsh(M_rand @ M_rand.T))
        assert np.allclose(eig_bio, eig_rand, atol=1e-4), "Pathway overlap spectrum must match exactly"

        print("[5/6] Checking capacity matching, forward/backward/EMA finiteness across models ...")
        n_genes = len(prep.selected_gene_symbols)
        fp_dim = 128
        batch = {
            "x_ctrl_norm": torch.randn(8, n_genes),
            "x_treat_norm": torch.randn(8, n_genes),
            "delta_raw": torch.randn(8, n_genes) * 0.3,
            "drug_fp": torch.randint(0, 2, (8, fp_dim)).float(),
            "log_dose_norm": torch.randn(8, 1),
        }

        bio = BioHJEPA(n_genes=n_genes, fp_dim=fp_dim, M_mask=M_bio, d_g=8, d_p=24, d_c=48, action_dim=32, action_hidden_dim=64)
        bio_2lvl = BioHJEPA(n_genes=n_genes, fp_dim=fp_dim, M_mask=M_bio, d_g=8, d_p=24, d_c=48, action_dim=32, action_hidden_dim=64, num_levels=2)
        bio_no_td = BioHJEPA(n_genes=n_genes, fp_dim=fp_dim, M_mask=M_bio, d_g=8, d_p=24, d_c=48, action_dim=32, action_hidden_dim=64, use_top_down=False)
        rand_m = BioHJEPA(n_genes=n_genes, fp_dim=fp_dim, M_mask=M_rand, d_g=8, d_p=24, d_c=48, action_dim=32, action_hidden_dim=64, hierarchy_mode="random")

        p_bio = count_parameters(bio)
        p_rand = count_parameters(rand_m)
        assert p_bio == p_rand, f"BioHJEPA ({p_bio}) and RandomHJEPA ({p_rand}) must have identical param counts"

        flat_h = compute_matched_flat_hidden_dim(p_bio, n_genes, fp_dim, action_dim=32, action_hidden_dim=64, z_dim=48)
        mlp_h = compute_matched_mlp_hidden_dim(p_bio, n_genes, fp_dim)
        flat = FlatJEPA(n_genes=n_genes, fp_dim=fp_dim, hidden_dim=flat_h, z_dim=48, action_dim=32, action_hidden_dim=64)
        mlp = ActionMLPBaseline(n_genes=n_genes, fp_dim=fp_dim, hidden_dim=mlp_h)

        print(
            f"    Param counts -> BioHJEPA: {p_bio:,} | RandomHJEPA: {p_rand:,} | "
            f"FlatJEPA (h={flat_h}): {count_parameters(flat):,} | ActionMLP (h={mlp_h}): {count_parameters(mlp):,}"
        )

        for name, mod in [
            ("bio_hjepa", bio),
            ("bio_hjepa_2level", bio_2lvl),
            ("bio_hjepa_no_td", bio_no_td),
            ("random_hjepa", rand_m),
            ("flat_jepa", flat),
            ("action_mlp", mlp),
        ]:
            mod.zero_grad()
            loss, loss_dict = mod.compute_losses(batch)
            assert torch.isfinite(loss), f"Non-finite loss for {name}: {loss_dict}"
            loss.backward()
            if hasattr(mod, "update_target_encoder"):
                mod.update_target_encoder(0.99)
            if hasattr(mod, "extract_latent_delta"):
                zd = mod.extract_latent_delta(batch["x_ctrl_norm"], batch["drug_fp"], batch["log_dose_norm"])
                assert torch.isfinite(zd).all(), f"Non-finite latent delta for {name}"

        print("[6/6] Running end-to-end smoke Experiment 1 CLI on synthetic config ...")
        repo_root = Path(__file__).resolve().parent.parent
        smoke_out = tmp_path / "smoke_results"
        cmd = [
            sys.executable,
            str(repo_root / "scripts" / "run_experiment1.py"),
            "--config",
            str(repo_root / "configs" / "exp1_smoke_synthetic.yaml"),
            "--output-dir",
            str(smoke_out),
        ]
        subprocess.run(cmd, check=True)
        assert (smoke_out / "summary_multiseed.csv").is_file()
        assert (smoke_out / "summary_multiseed.md").is_file()

    print("\nALL VERIFICATION CHECKS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
