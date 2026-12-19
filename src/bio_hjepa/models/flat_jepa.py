"""Capacity-matched Flat-JEPA baseline (no biological or hierarchical latent decomposition)."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from bio_hjepa.models.components import (
    ActionEncoder,
    FiLMResidualBlock,
    VICRegLoss,
    pearson_cosine_effect_loss,
    update_ema,
)
from bio_hjepa.utils.io import count_parameters


class _FlatEncoder(nn.Module):
    def __init__(self, n_genes: int, hidden_dim: int, z_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_genes, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, z_dim),
            nn.LayerNorm(z_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FlatJEPA(nn.Module):
    """Single-level action-conditioned JEPA with optional capacity matching to Bio-HJEPA."""

    def __init__(
        self,
        n_genes: int,
        fp_dim: int,
        hidden_dim: int = 256,
        z_dim: int = 128,
        action_dim: int = 64,
        action_hidden_dim: int = 128,
        dropout: float = 0.1,
        delta_pred_weight: float = 1.0,
        lambda_reg: float = 0.1,
        lambda_eff: float = 1.0,
        vicreg_var_weight: float = 1.0,
        vicreg_cov_weight: float = 0.04,
        effect_pearson_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.fp_dim = fp_dim
        self.hidden_dim = hidden_dim
        self.z_dim = z_dim
        self.delta_pred_weight = float(delta_pred_weight)
        self.lambda_reg = float(lambda_reg)
        self.lambda_eff = float(lambda_eff)
        self.effect_pearson_weight = float(effect_pearson_weight)

        self.online_encoder = _FlatEncoder(n_genes, hidden_dim, z_dim, dropout=dropout)
        self.target_encoder = copy.deepcopy(self.online_encoder)
        for param in self.target_encoder.parameters():
            param.requires_grad = False

        self.action_encoder = ActionEncoder(
            fp_dim=fp_dim,
            action_dim=action_dim,
            hidden_dim=action_hidden_dim,
            dropout=dropout,
        )
        self.predictor = FiLMResidualBlock(dim=z_dim, cond_dim=action_dim, dropout=dropout)
        self.delta_readout = nn.Sequential(
            nn.LayerNorm(z_dim),
            nn.Linear(z_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_genes),
        )
        self.vicreg = VICRegLoss(var_weight=vicreg_var_weight, cov_weight=vicreg_cov_weight)

    @torch.no_grad()
    def update_target_encoder(self, momentum: float) -> None:
        update_ema(self.online_encoder, self.target_encoder, momentum)

    def forward(
        self,
        x_ctrl_norm: torch.Tensor,
        drug_fp: torch.Tensor,
        log_dose_norm: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        z_ctrl = self.online_encoder(x_ctrl_norm)
        action = self.action_encoder(drug_fp, log_dose_norm)
        z_hat = self.predictor(z_ctrl, action)
        delta_z_hat = z_hat - z_ctrl
        delta_x_hat = self.delta_readout(delta_z_hat)
        return {
            "z_ctrl": z_ctrl,
            "z_hat": z_hat,
            "delta_z_hat": delta_z_hat,
            "delta_x_hat": delta_x_hat,
        }

    @torch.no_grad()
    def extract_latent_delta(
        self,
        x_ctrl_norm: torch.Tensor,
        drug_fp: torch.Tensor,
        log_dose_norm: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward(x_ctrl_norm, drug_fp, log_dose_norm)["delta_z_hat"]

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
            z_tgt = self.target_encoder(x_treat_norm)
            z_ctrl_tgt = self.target_encoder(x_ctrl_norm)

        l_state = F.mse_loss(
            F.layer_norm(out["z_hat"], (out["z_hat"].shape[-1],)),
            F.layer_norm(z_tgt, (z_tgt.shape[-1],)),
        )
        if self.delta_pred_weight > 0.0:
            l_pred = l_state + self.delta_pred_weight * F.mse_loss(
                out["z_hat"] - out["z_ctrl"], z_tgt - z_ctrl_tgt
            )
        else:
            l_pred = l_state

        l_reg = x_ctrl_norm.new_tensor(0.0)
        if self.lambda_reg > 0.0:
            l_reg = self.vicreg(out["z_ctrl"]) + self.vicreg(out["z_hat"])

        l_eff = x_ctrl_norm.new_tensor(0.0)
        if self.lambda_eff > 0.0:
            huber = F.smooth_l1_loss(out["delta_x_hat"], delta_raw, beta=0.25)
            pcorr = pearson_cosine_effect_loss(out["delta_x_hat"], delta_raw)
            l_eff = huber + self.effect_pearson_weight * pcorr

        total = l_pred + self.lambda_reg * l_reg + self.lambda_eff * l_eff
        return total, {
            "loss_total": float(total.detach().item()),
            "loss_pred": float(l_pred.detach().item()),
            "loss_cons": 0.0,
            "loss_reg": float(l_reg.detach().item()),
            "loss_eff": float(l_eff.detach().item()),
        }


def compute_matched_flat_hidden_dim(
    target_params: int,
    n_genes: int,
    fp_dim: int,
    action_dim: int = 64,
    action_hidden_dim: int = 128,
    z_dim: int = 128,
    min_hidden: int = 16,
    max_hidden: int = 2048,
) -> int:
    """Solve for `hidden_dim` so FlatJEPA's trainable parameter count closely matches `target_params`."""
    best_h = min_hidden
    best_diff = float("inf")
    # Linear parameter cost per hidden unit is ~2*n_genes + 2*z_dim + 4
    low, high = min_hidden, max_hidden
    while low <= high:
        mid = (low + high) // 2
        probe = FlatJEPA(
            n_genes=n_genes,
            fp_dim=fp_dim,
            hidden_dim=mid,
            z_dim=z_dim,
            action_dim=action_dim,
            action_hidden_dim=action_hidden_dim,
        )
        n_p = count_parameters(probe, trainable_only=True)
        diff = abs(n_p - target_params)
        if diff < best_diff:
            best_diff = diff
            best_h = mid
        if n_p < target_params:
            low = mid + 1
        elif n_p > target_params:
            high = mid - 1
        else:
            break
    return int(best_h)
