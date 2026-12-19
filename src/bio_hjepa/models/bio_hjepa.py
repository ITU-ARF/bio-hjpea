"""Bio-HJEPA: Hierarchical Action-Conditioned Joint-Embedding Predictive Architecture.

Supports:
  - 3-level hierarchy (gene -> pathway -> cell) and 2-level ablation (pathway -> cell).
  - Both biological pathway mask (`M_bio`) and capacity-/sparsity-matched random mask (`M_rand`).
  - Explicit coupled action-conditioned residual predictors at every latent level with optional
    top-down delta conditioning.
  - Modular objective weights (`lambda_cons`, `lambda_reg`, `lambda_eff`) for clean ablations.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bio_hjepa.models.components import (
    ActionEncoder,
    FiLMResidualBlock,
    MaskedGeneToPathway,
    PathwayToCell,
    VICRegLoss,
    pearson_cosine_effect_loss,
    update_ema,
)


class _GeneEncoder(nn.Module):
    """Per-gene encoder producing (B, G, d_g) with zero unconstrained cross-gene mixing."""

    def __init__(self, n_genes: int, d_g: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.gene_emb = nn.Parameter(torch.randn(1, n_genes, d_g) * 0.02)
        self.val_proj = nn.Sequential(
            nn.Linear(1, d_g),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_g, d_g),
        )
        self.norm = nn.LayerNorm(d_g)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, G) -> (B, G, d_g)
        xv = x.unsqueeze(-1)
        return self.norm(self.val_proj(xv) + self.gene_emb.to(x.dtype))


class _HierarchicalEncoder(nn.Module):
    """Online/target hierarchical encoder: gene -> pathway -> cell."""

    def __init__(
        self,
        n_genes: int,
        n_pathways: int,
        d_g: int,
        d_p: int,
        d_c: int,
        M_bin: torch.Tensor,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.gene_enc = _GeneEncoder(n_genes=n_genes, d_g=d_g, dropout=dropout)
        self.pathway_enc = MaskedGeneToPathway(
            n_genes=n_genes,
            n_pathways=n_pathways,
            d_g=d_g,
            d_p=d_p,
            M_bin=M_bin,
            dropout=dropout,
        )
        self.cell_enc = PathwayToCell(
            n_pathways=n_pathways,
            d_p=d_p,
            d_c=d_c,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_g = self.gene_enc(x)
        z_p = self.pathway_enc(z_g)
        z_c = self.cell_enc(z_p)
        return z_g, z_p, z_c


class BioHJEPA(nn.Module):
    """Biologically (or randomly) structured hierarchical JEPA for drug perturbation prediction."""

    def __init__(
        self,
        n_genes: int,
        fp_dim: int,
        M_mask: np.ndarray,
        d_g: int = 16,
        d_p: int = 64,
        d_c: int = 128,
        action_dim: int = 64,
        action_hidden_dim: int = 128,
        dropout: float = 0.1,
        num_levels: int = 3,
        use_top_down: bool = True,
        w_pred_g: float = 1.0,
        w_pred_p: float = 1.0,
        w_pred_c: float = 1.0,
        delta_pred_weight: float = 1.0,
        lambda_cons: float = 0.5,
        lambda_reg: float = 0.1,
        lambda_eff: float = 1.0,
        vicreg_var_weight: float = 1.0,
        vicreg_cov_weight: float = 0.04,
        effect_pearson_weight: float = 0.5,
        hierarchy_mode: str = "biological",
    ) -> None:
        super().__init__()
        if num_levels not in (2, 3):
            raise ValueError(f"num_levels must be 2 or 3, got {num_levels}")

        self.n_genes = n_genes
        self.fp_dim = fp_dim
        self.n_pathways = int(M_mask.shape[0])
        self.d_g = d_g
        self.d_p = d_p
        self.d_c = d_c
        self.action_dim = action_dim
        self.num_levels = num_levels
        self.use_top_down = use_top_down
        self.hierarchy_mode = hierarchy_mode

        # Loss weights
        self.w_pred_g = float(w_pred_g)
        self.w_pred_p = float(w_pred_p)
        self.w_pred_c = float(w_pred_c)
        self.delta_pred_weight = float(delta_pred_weight)
        self.lambda_cons = float(lambda_cons)
        self.lambda_reg = float(lambda_reg)
        self.lambda_eff = float(lambda_eff)
        self.effect_pearson_weight = float(effect_pearson_weight)

        M_bin = torch.from_numpy((M_mask > 0).astype(np.float32))
        col_denom = M_bin.sum(dim=0, keepdim=True).clamp_min(1.0)
        M_p2g = M_bin / col_denom  # (P, G), each gene column sums to 1 over its pathways
        self.register_buffer("M_p2g", M_p2g)

        # Online hierarchical encoder
        self.online_encoder = _HierarchicalEncoder(
            n_genes=n_genes,
            n_pathways=self.n_pathways,
            d_g=d_g,
            d_p=d_p,
            d_c=d_c,
            M_bin=M_bin,
            dropout=dropout,
        )

        # EMA target encoder (frozen gradients)
        self.target_encoder = copy.deepcopy(self.online_encoder)
        for param in self.target_encoder.parameters():
            param.requires_grad = False

        # Shared drug + dose action encoder
        self.action_encoder = ActionEncoder(
            fp_dim=fp_dim,
            action_dim=action_dim,
            hidden_dim=action_hidden_dim,
            dropout=dropout,
        )

        # --- Level 3 (cell) predictor ---
        self.pred_c = FiLMResidualBlock(dim=d_c, cond_dim=action_dim, dropout=dropout)

        # --- Level 2 (pathway) predictor ---
        if use_top_down:
            self.td_c_to_p = nn.Linear(d_c, action_dim)
            p_cond_dim = action_dim
        else:
            self.td_c_to_p = None
            p_cond_dim = action_dim
        self.pred_p = FiLMResidualBlock(dim=d_p, cond_dim=p_cond_dim, dropout=dropout)

        # --- Level 1 (gene) predictor (3-level mode only) ---
        if num_levels == 3:
            if use_top_down:
                self.td_p_to_g = nn.Linear(d_p, action_dim)
                g_cond_dim = action_dim
            else:
                self.td_p_to_g = None
                g_cond_dim = action_dim
            self.pred_g = FiLMResidualBlock(dim=d_g, cond_dim=g_cond_dim, dropout=dropout)
            self.delta_readout = nn.Sequential(
                nn.LayerNorm(d_g * 2),
                nn.Linear(d_g * 2, d_g * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_g * 2, 1),
            )
        else:
            self.td_p_to_g = None
            self.pred_g = None
            self.delta_readout = nn.Sequential(
                nn.LayerNorm(d_p),
                nn.Linear(d_p, d_p),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_p, 1),
            )

        self.vicreg = VICRegLoss(
            var_weight=vicreg_var_weight,
            cov_weight=vicreg_cov_weight,
        )

    @torch.no_grad()
    def update_target_encoder(self, momentum: float) -> None:
        update_ema(self.online_encoder, self.target_encoder, momentum)

    def _predict_transitions(
        self,
        z_g_ctrl: torch.Tensor,
        z_p_ctrl: torch.Tensor,
        z_c_ctrl: torch.Tensor,
        action: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # Cell-level transition
        z_c_hat = self.pred_c(z_c_ctrl, action)
        delta_c_hat = z_c_hat - z_c_ctrl

        # Pathway-level transition (optionally conditioned on top-down cell delta)
        if self.use_top_down and self.td_c_to_p is not None:
            cond_p = action + self.td_c_to_p(delta_c_hat)
        else:
            cond_p = action
        z_p_hat = self.pred_p(z_p_ctrl, cond_p)
        delta_p_hat = z_p_hat - z_p_ctrl

        # Gene-level transition (3-level) or pathway-projected delta readout (2-level)
        if self.num_levels == 3 and self.pred_g is not None:
            if self.use_top_down and self.td_p_to_g is not None:
                # Project pathway delta to member genes strictly through M_p2g
                td_p_gene = torch.einsum("pg,bpd->bgd", self.M_p2g.to(delta_p_hat.dtype), delta_p_hat)
                cond_g = action.unsqueeze(1) + self.td_p_to_g(td_p_gene)
            else:
                cond_g = action
            z_g_hat = self.pred_g(z_g_ctrl, cond_g)
            delta_g_hat = z_g_hat - z_g_ctrl
            readout_in = torch.cat([delta_g_hat, z_g_ctrl], dim=-1)
            delta_x_hat = self.delta_readout(readout_in).squeeze(-1)
        else:
            z_g_hat = None
            delta_g_hat = None
            p_delta_gene = torch.einsum("pg,bpd->bgd", self.M_p2g.to(delta_p_hat.dtype), delta_p_hat)
            delta_x_hat = self.delta_readout(p_delta_gene).squeeze(-1)

        return {
            "z_g_hat": z_g_hat,
            "z_p_hat": z_p_hat,
            "z_c_hat": z_c_hat,
            "delta_g_hat": delta_g_hat,
            "delta_p_hat": delta_p_hat,
            "delta_c_hat": delta_c_hat,
            "delta_x_hat": delta_x_hat,
        }

    def forward(
        self,
        x_ctrl_norm: torch.Tensor,
        drug_fp: torch.Tensor,
        log_dose_norm: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        z_g_ctrl, z_p_ctrl, z_c_ctrl = self.online_encoder(x_ctrl_norm)
        action = self.action_encoder(drug_fp, log_dose_norm)
        out = self._predict_transitions(z_g_ctrl, z_p_ctrl, z_c_ctrl, action)
        out["z_g_ctrl"] = z_g_ctrl
        out["z_p_ctrl"] = z_p_ctrl
        out["z_c_ctrl"] = z_c_ctrl
        return out

    @torch.no_grad()
    def extract_latent_delta(
        self,
        x_ctrl_norm: torch.Tensor,
        drug_fp: torch.Tensor,
        log_dose_norm: torch.Tensor,
    ) -> torch.Tensor:
        """Return compact predicted latent transition vector for post-hoc Ridge readout probing."""
        out = self.forward(x_ctrl_norm, drug_fp, log_dose_norm)
        dc = out["delta_c_hat"]
        dp = out["delta_p_hat"]
        # Concatenate cell-level delta with pathway-level pooled summary (mean & max-abs-signed norm)
        dp_mean = dp.mean(dim=1)
        dp_std = dp.std(dim=1, unbiased=False)
        dp_energy = dp.norm(dim=-1)  # (B, P): per-pathway perturbation magnitude
        parts = [dc, dp_mean, dp_std, dp_energy]
        if out["delta_g_hat"] is not None:
            parts.append(out["delta_g_hat"].mean(dim=1))
        return torch.cat(parts, dim=-1)

    def _level_pred_loss(
        self,
        z_hat: torch.Tensor,
        z_tgt: torch.Tensor,
        z_ctrl: torch.Tensor,
        z_ctrl_tgt: torch.Tensor,
    ) -> torch.Tensor:
        # Normalized MSE for state prediction + explicit delta-matching to prevent collapse
        state_loss = F.mse_loss(F.layer_norm(z_hat, (z_hat.shape[-1],)), F.layer_norm(z_tgt, (z_tgt.shape[-1],)))
        if self.delta_pred_weight > 0.0:
            d_hat = z_hat - z_ctrl
            d_tgt = z_tgt - z_ctrl_tgt
            delta_loss = F.mse_loss(d_hat, d_tgt)
            return state_loss + self.delta_pred_weight * delta_loss
        return state_loss

    def compute_losses(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        x_ctrl_norm = batch["x_ctrl_norm"]
        x_treat_norm = batch["x_treat_norm"]
        delta_raw = batch["delta_raw"]
        drug_fp = batch["drug_fp"]
        log_dose_norm = batch["log_dose_norm"]

        out = self.forward(x_ctrl_norm, drug_fp, log_dose_norm)

        with torch.no_grad():
            z_g_tgt, z_p_tgt, z_c_tgt = self.target_encoder(x_treat_norm)
            z_g_ctgt, z_p_ctgt, z_c_ctgt = self.target_encoder(x_ctrl_norm)

        # 1. Prediction loss across levels
        l_pred_c = self._level_pred_loss(out["z_c_hat"], z_c_tgt, out["z_c_ctrl"], z_c_ctgt)
        l_pred_p = self._level_pred_loss(out["z_p_hat"], z_p_tgt, out["z_p_ctrl"], z_p_ctgt)
        l_pred = self.w_pred_c * l_pred_c + self.w_pred_p * l_pred_p
        l_pred_g = x_ctrl_norm.new_tensor(0.0)
        if self.num_levels == 3 and out["z_g_hat"] is not None:
            l_pred_g = self._level_pred_loss(out["z_g_hat"], z_g_tgt, out["z_g_ctrl"], z_g_ctgt)
            l_pred = l_pred + self.w_pred_g * l_pred_g

        # 2. Cross-level consistency loss between aggregated lower predictions and upper predictions
        l_cons = x_ctrl_norm.new_tensor(0.0)
        if self.lambda_cons > 0.0:
            z_c_from_p = self.online_encoder.cell_enc(out["z_p_hat"])
            l_cons_pc = F.mse_loss(
                F.layer_norm(z_c_from_p, (z_c_from_p.shape[-1],)),
                F.layer_norm(out["z_c_hat"], (out["z_c_hat"].shape[-1],)),
            )
            l_cons = l_cons + l_cons_pc
            if self.num_levels == 3 and out["z_g_hat"] is not None:
                z_p_from_g = self.online_encoder.pathway_enc(out["z_g_hat"])
                l_cons_gp = F.mse_loss(
                    F.layer_norm(z_p_from_g, (z_p_from_g.shape[-1],)),
                    F.layer_norm(out["z_p_hat"], (out["z_p_hat"].shape[-1],)),
                )
                l_cons = l_cons + l_cons_gp

        # 3. Anti-collapse VICReg regularization
        l_reg = x_ctrl_norm.new_tensor(0.0)
        if self.lambda_reg > 0.0:
            l_reg = (
                self.vicreg(out["z_c_ctrl"])
                + self.vicreg(out["z_c_hat"])
                + 0.5 * self.vicreg(out["z_p_hat"].mean(dim=1))
            )

        # 4. Observable expression effect-preservation loss
        l_eff = x_ctrl_norm.new_tensor(0.0)
        if self.lambda_eff > 0.0:
            huber = F.smooth_l1_loss(out["delta_x_hat"], delta_raw, beta=0.25)
            pcorr = pearson_cosine_effect_loss(out["delta_x_hat"], delta_raw)
            l_eff = huber + self.effect_pearson_weight * pcorr

        total = (
            l_pred
            + self.lambda_cons * l_cons
            + self.lambda_reg * l_reg
            + self.lambda_eff * l_eff
        )

        metrics: dict[str, float] = {
            "loss_total": float(total.detach().item()),
            "loss_pred": float(l_pred.detach().item()),
            "loss_pred_g": float(l_pred_g.detach().item()),
            "loss_pred_p": float(l_pred_p.detach().item()),
            "loss_pred_c": float(l_pred_c.detach().item()),
            "loss_cons": float(l_cons.detach().item()),
            "loss_reg": float(l_reg.detach().item()),
            "loss_eff": float(l_eff.detach().item()),
        }
        return total, metrics
