"""Null, mean-effect, Ridge regression, and supervised action-conditioned MLP baselines."""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge

from bio_hjepa.models.components import pearson_cosine_effect_loss
from bio_hjepa.utils.io import count_parameters

logger = logging.getLogger(__name__)


def _mean_sample_pearson(pred: np.ndarray, true: np.ndarray, eps: float = 1e-8) -> float:
    pc = pred - pred.mean(axis=1, keepdims=True)
    tc = true - true.mean(axis=1, keepdims=True)
    num = (pc * tc).sum(axis=1)
    den = np.sqrt((pc ** 2).sum(axis=1) * (tc ** 2).sum(axis=1)) + eps
    valid = den > eps * 10
    if not np.any(valid):
        return 0.0
    return float(np.mean(num[valid] / den[valid]))


class NoChangeBaseline:
    """Predicts zero perturbation response (treated == control)."""

    n_params = 0

    def fit(self, delta_train: np.ndarray) -> "NoChangeBaseline":
        self.n_genes = int(delta_train.shape[1])
        return self

    def predict(self, n_samples: int) -> np.ndarray:
        return np.zeros((n_samples, self.n_genes), dtype=np.float32)


class GlobalMeanEffectBaseline:
    """Predicts the training-set average treated-minus-control delta for every query."""

    n_params = 0

    def __init__(self) -> None:
        self.mean_delta: np.ndarray | None = None

    def fit(self, delta_train: np.ndarray) -> "GlobalMeanEffectBaseline":
        self.mean_delta = delta_train.mean(axis=0, keepdims=True).astype(np.float32)
        self.n_params = int(self.mean_delta.size)
        return self

    def predict(self, n_samples: int) -> np.ndarray:
        if self.mean_delta is None:
            raise RuntimeError("Baseline not fit.")
        return np.repeat(self.mean_delta, n_samples, axis=0)


class CellLineMeanEffectBaseline:
    """Predicts per-cell-line training mean delta, falling back to global mean for unseen cell lines."""

    n_params = 0

    def __init__(self) -> None:
        self.global_mean: np.ndarray | None = None
        self.per_cell_mean: dict[str, np.ndarray] = {}

    def fit(self, delta_train: np.ndarray, cell_lines_train: Sequence[str]) -> "CellLineMeanEffectBaseline":
        self.global_mean = delta_train.mean(axis=0).astype(np.float32)
        cls = np.asarray([str(c) for c in cell_lines_train])
        self.per_cell_mean = {}
        for cl in sorted(set(cls)):
            mask = cls == cl
            self.per_cell_mean[cl] = delta_train[mask].mean(axis=0).astype(np.float32)
        self.n_params = int(self.global_mean.size * (len(self.per_cell_mean) + 1))
        return self

    def predict(self, cell_lines: Sequence[str]) -> np.ndarray:
        if self.global_mean is None:
            raise RuntimeError("Baseline not fit.")
        rows = [self.per_cell_mean.get(str(cl), self.global_mean) for cl in cell_lines]
        return np.stack(rows, axis=0).astype(np.float32)


class RidgeDeltaBaseline:
    """Multi-output Ridge regression on [x_ctrl_norm, drug_fp, log_dose_norm] -> delta_raw."""

    def __init__(self, alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0, 1000.0)) -> None:
        self.alphas = list(alphas)
        self.best_alpha: float = float(self.alphas[0])
        self.model: Ridge | None = None
        self.n_params: int = 0

    @staticmethod
    def _build_X(x_ctrl_norm: np.ndarray, drug_fp: np.ndarray, log_dose_norm: np.ndarray) -> np.ndarray:
        dose = np.asarray(log_dose_norm, dtype=np.float32).reshape(-1, 1)
        return np.concatenate([x_ctrl_norm, drug_fp, dose], axis=1).astype(np.float32)

    def fit(
        self,
        x_ctrl_train: np.ndarray,
        fp_train: np.ndarray,
        dose_train: np.ndarray,
        delta_train: np.ndarray,
        x_ctrl_val: np.ndarray,
        fp_val: np.ndarray,
        dose_val: np.ndarray,
        delta_val: np.ndarray,
    ) -> "RidgeDeltaBaseline":
        X_tr = self._build_X(x_ctrl_train, fp_train, dose_train)
        X_va = self._build_X(x_ctrl_val, fp_val, dose_val)

        best_key = (-float("inf"), -float("inf"))
        best_model: Ridge | None = None
        best_alpha = float(self.alphas[0])

        for alpha in self.alphas:
            reg = Ridge(alpha=float(alpha))
            reg.fit(X_tr, delta_train)
            pred_va = reg.predict(X_va).astype(np.float32)
            r = _mean_sample_pearson(pred_va, delta_val)
            neg_mse = -float(np.mean((pred_va - delta_val) ** 2))
            key = (r, neg_mse)
            if key > best_key:
                best_key = key
                best_model = reg
                best_alpha = float(alpha)

        self.model = best_model
        self.best_alpha = best_alpha
        assert self.model is not None
        self.n_params = int(self.model.coef_.size + self.model.intercept_.size)
        logger.info("RidgeDeltaBaseline selected alpha=%.3g (val Pearson=%.4f)", self.best_alpha, best_key[0])
        return self

    def predict(
        self,
        x_ctrl_norm: np.ndarray,
        drug_fp: np.ndarray,
        log_dose_norm: np.ndarray,
    ) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("RidgeDeltaBaseline not fit.")
        X = self._build_X(x_ctrl_norm, drug_fp, log_dose_norm)
        return self.model.predict(X).astype(np.float32)


class ActionMLPBaseline(nn.Module):
    """Supervised action-conditioned MLP baseline predicting delta_raw directly."""

    def __init__(
        self,
        n_genes: int,
        fp_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        effect_pearson_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.fp_dim = fp_dim
        self.hidden_dim = hidden_dim
        self.effect_pearson_weight = float(effect_pearson_weight)

        in_dim = n_genes + fp_dim + 1
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_genes),
        )

    def forward(
        self,
        x_ctrl_norm: torch.Tensor,
        drug_fp: torch.Tensor,
        log_dose_norm: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if log_dose_norm.ndim == 1:
            log_dose_norm = log_dose_norm.unsqueeze(-1)
        x = torch.cat([x_ctrl_norm, drug_fp, log_dose_norm], dim=-1)
        delta_x_hat = self.net(x)
        return {"delta_x_hat": delta_x_hat}

    def compute_losses(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        out = self.forward(batch["x_ctrl_norm"], batch["drug_fp"], batch["log_dose_norm"])
        pred = out["delta_x_hat"]
        target = batch["delta_raw"]
        huber = F.smooth_l1_loss(pred, target, beta=0.25)
        pcorr = pearson_cosine_effect_loss(pred, target)
        total = huber + self.effect_pearson_weight * pcorr
        return total, {
            "loss_total": float(total.detach().item()),
            "loss_eff": float(total.detach().item()),
        }


def compute_matched_mlp_hidden_dim(
    target_params: int,
    n_genes: int,
    fp_dim: int,
    min_hidden: int = 16,
    max_hidden: int = 2048,
) -> int:
    """Solve for `hidden_dim` so ActionMLPBaseline matches `target_params`."""
    best_h = min_hidden
    best_diff = float("inf")
    low, high = min_hidden, max_hidden
    while low <= high:
        mid = (low + high) // 2
        probe = ActionMLPBaseline(n_genes=n_genes, fp_dim=fp_dim, hidden_dim=mid)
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
