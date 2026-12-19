"""Shared neural building blocks for Bio-HJEPA and Flat-JEPA."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def update_ema(online_module: nn.Module, target_module: nn.Module, momentum: float) -> None:
    """In-place exponential moving average update: target <- m * target + (1 - m) * online."""
    with torch.no_grad():
        for p_online, p_target in zip(online_module.parameters(), target_module.parameters()):
            p_target.data.mul_(momentum).add_(p_online.data, alpha=1.0 - momentum)
        for b_online, b_target in zip(online_module.buffers(), target_module.buffers()):
            b_target.copy_(b_online)


class ActionEncoder(nn.Module):
    """Encodes [Morgan fingerprint, normalized log10(dose)] into a dense action embedding."""

    def __init__(
        self,
        fp_dim: int,
        action_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(fp_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, action_dim),
            nn.LayerNorm(action_dim),
            nn.GELU(),
        )

    def forward(self, drug_fp: torch.Tensor, log_dose_norm: torch.Tensor) -> torch.Tensor:
        if log_dose_norm.ndim == 1:
            log_dose_norm = log_dose_norm.unsqueeze(-1)
        x = torch.cat([drug_fp, log_dose_norm], dim=-1)
        return self.net(x)


class FiLMResidualBlock(nn.Module):
    """Feature-wise Linear Modulation residual block supporting (B, D) and (B, N, D) inputs."""

    def __init__(
        self,
        dim: int,
        cond_dim: int,
        hidden_mult: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.film = nn.Linear(cond_dim, dim * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

        hid = dim * hidden_mult
        self.mlp = nn.Sequential(
            nn.Linear(dim, hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, dim),
            nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma_beta = self.film(cond)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        if h.ndim == 3 and gamma.ndim == 2:
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        h_mod = (1.0 + gamma) * self.norm(h) + beta
        return h + self.mlp(h_mod)


class VICRegLoss(nn.Module):
    """Variance + Covariance anti-collapse regularizer (safe for small/unit batches)."""

    def __init__(
        self,
        var_weight: float = 1.0,
        cov_weight: float = 0.04,
        gamma: float = 1.0,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.var_weight = var_weight
        self.cov_weight = cov_weight
        self.gamma = gamma
        self.eps = eps

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Compute variance-hinge + off-diagonal covariance loss on (N, D) representations."""
        if z.ndim > 2:
            z = z.reshape(-1, z.shape[-1])
        n, d = z.shape
        if n < 2:
            return z.new_tensor(0.0)

        # Compute statistics in float32 for numerical stability under AMP
        zf = z.float()
        std = torch.sqrt(zf.var(dim=0, unbiased=False) + self.eps)
        var_loss = F.relu(self.gamma - std).mean()

        if d < 2 or self.cov_weight <= 0.0:
            return (self.var_weight * var_loss).to(z.dtype)

        zc = zf - zf.mean(dim=0, keepdim=True)
        cov = (zc.T @ zc) / float(n - 1)
        diag = torch.diagonal(cov)
        cov_loss = (cov.pow(2).sum() - diag.pow(2).sum()) / float(d)
        return (self.var_weight * var_loss + self.cov_weight * cov_loss).to(z.dtype)


class MaskedGeneToPathway(nn.Module):
    """Sparse masked aggregation from gene tokens (B, G, d_g) to pathway tokens (B, P, d_p).

    Strictly enforces zero cross-talk outside the incidence matrix `M_bin` (P, G).
    Uses learned per-gene attention gating normalized over each pathway's member genes.
    """

    def __init__(
        self,
        n_genes: int,
        n_pathways: int,
        d_g: int,
        d_p: int,
        M_bin: torch.Tensor,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.n_pathways = n_pathways
        self.d_g = d_g
        self.d_p = d_p

        mask_binary = (M_bin > 0).float()
        self.register_buffer("M_bin", mask_binary)

        self.proj = nn.Linear(d_g, d_p)
        self.gate_proj = nn.Linear(d_g, 1)
        self.pathway_emb = nn.Parameter(torch.randn(1, n_pathways, d_p) * 0.02)

        self.post_mlp = nn.Sequential(
            nn.LayerNorm(d_p),
            nn.Linear(d_p, d_p),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_p, d_p),
        )
        self.out_norm = nn.LayerNorm(d_p)

    def forward(self, z_g: torch.Tensor) -> torch.Tensor:
        """Aggregate z_g (B, G, d_g) -> z_p (B, P, d_p) via strictly masked pathway membership."""
        # Project gene representations into pathway dimension and compute content-aware gates
        # (avoids dead zero-masked P x G parameters for fair capacity matching).
        h_g = self.proj(z_g)  # (B, G, d_p)
        g_score = torch.sigmoid(self.gate_proj(z_g))  # (B, G, 1)
        mask = self.M_bin.to(h_g.dtype)  # (P, G)

        # Strictly masked weighted aggregation: (P, G) x (B, G, d_p) -> (B, P, d_p)
        num = torch.einsum("pg,bgd->bpd", mask, h_g * g_score)
        den = torch.einsum("pg,bg->bp", mask, g_score.squeeze(-1)).unsqueeze(-1).clamp_min(1e-6)
        agg = (num / den) + self.pathway_emb.to(h_g.dtype)
        return self.out_norm(agg + self.post_mlp(agg))


class PathwayToCell(nn.Module):
    """Attention pooling from pathway tokens (B, P, d_p) to cell-state latent (B, d_c)."""

    def __init__(
        self,
        n_pathways: int,
        d_p: int,
        d_c: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_pathways = n_pathways
        self.attn_score = nn.Sequential(
            nn.LayerNorm(d_p),
            nn.Linear(d_p, max(d_p // 2, 8)),
            nn.Tanh(),
            nn.Linear(max(d_p // 2, 8), 1),
        )
        self.proj = nn.Sequential(
            nn.LayerNorm(d_p * 2),
            nn.Linear(d_p * 2, d_c),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_c, d_c),
            nn.LayerNorm(d_c),
        )

    def forward(self, z_p: torch.Tensor) -> torch.Tensor:
        """Pool z_p (B, P, d_p) -> z_c (B, d_c) combining attention and mean pooling."""
        scores = self.attn_score(z_p)  # (B, P, 1)
        attn = torch.softmax(scores, dim=1)
        z_attn = (attn * z_p).sum(dim=1)  # (B, d_p)
        z_mean = z_p.mean(dim=1)          # (B, d_p)
        return self.proj(torch.cat([z_attn, z_mean], dim=-1))


def pearson_cosine_effect_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """1 - mean sample-wise Pearson correlation between predicted and true deltas (B, G)."""
    pf = pred.float()
    tf = target.float()
    pc = pf - pf.mean(dim=-1, keepdim=True)
    tc = tf - tf.mean(dim=-1, keepdim=True)
    num = (pc * tc).sum(dim=-1)
    den = torch.sqrt((pc.pow(2).sum(dim=-1) + eps) * (tc.pow(2).sum(dim=-1) + eps))
    corr = num / den
    return (1.0 - corr).mean().to(pred.dtype)
