"""Training, EMA scheduling, AMP, early stopping, and post-hoc frozen-latent Ridge readout."""

from __future__ import annotations

import copy
import logging
import math
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


def resolve_device(device_spec: str = "auto") -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def _select_amp_dtype(device: torch.device, use_amp: bool) -> tuple[bool, torch.dtype | None]:
    if not use_amp or device.type != "cuda":
        return False, None
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _sample_pearson_mean(pred: np.ndarray, true: np.ndarray, eps: float = 1e-8) -> float:
    pc = pred - pred.mean(axis=1, keepdims=True)
    tc = true - true.mean(axis=1, keepdims=True)
    num = (pc * tc).sum(axis=1)
    den = np.sqrt((pc ** 2).sum(axis=1) * (tc ** 2).sum(axis=1)) + eps
    valid = den > eps * 10
    if not np.any(valid):
        return 0.0
    return float(np.mean(num[valid] / den[valid]))


def _cosine_value(step: int, total_steps: int, start: float, end: float) -> float:
    if total_steps <= 1:
        return end
    frac = min(max(step / float(total_steps - 1), 0.0), 1.0)
    return end - 0.5 * (end - start) * (1.0 + math.cos(math.pi * frac))


@torch.no_grad()
def predict_model_deltas(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference on `loader` returning (delta_pred, delta_true) sorted by dataset idx."""
    model.eval()
    amp_enabled, amp_dtype = _select_amp_dtype(device, use_amp)
    preds: list[np.ndarray] = []
    trues: list[np.ndarray] = []
    idxs: list[np.ndarray] = []

    for batch in loader:
        b = _move_batch(batch, device)
        if amp_enabled and amp_dtype is not None:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                out = model(b["x_ctrl_norm"], b["drug_fp"], b["log_dose_norm"])
        else:
            out = model(b["x_ctrl_norm"], b["drug_fp"], b["log_dose_norm"])
        preds.append(out["delta_x_hat"].float().cpu().numpy())
        trues.append(b["delta_raw"].float().cpu().numpy())
        idxs.append(b["idx"].cpu().numpy())

    pred_mat = np.concatenate(preds, axis=0)
    true_mat = np.concatenate(trues, axis=0)
    idx_arr = np.concatenate(idxs, axis=0)
    order = np.argsort(idx_arr)
    return pred_mat[order].astype(np.float32), true_mat[order].astype(np.float32)


@torch.no_grad()
def extract_latent_deltas(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract frozen predicted latent deltas (for post-hoc Ridge probing when lambda_eff == 0)."""
    model.eval()
    amp_enabled, amp_dtype = _select_amp_dtype(device, use_amp)
    latents: list[np.ndarray] = []
    trues: list[np.ndarray] = []
    idxs: list[np.ndarray] = []

    for batch in loader:
        b = _move_batch(batch, device)
        if amp_enabled and amp_dtype is not None:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                z_d = model.extract_latent_delta(b["x_ctrl_norm"], b["drug_fp"], b["log_dose_norm"])
        else:
            z_d = model.extract_latent_delta(b["x_ctrl_norm"], b["drug_fp"], b["log_dose_norm"])
        latents.append(z_d.float().cpu().numpy())
        trues.append(b["delta_raw"].float().cpu().numpy())
        idxs.append(b["idx"].cpu().numpy())

    lat_mat = np.concatenate(latents, axis=0)
    true_mat = np.concatenate(trues, axis=0)
    idx_arr = np.concatenate(idxs, axis=0)
    order = np.argsort(idx_arr)
    return lat_mat[order].astype(np.float32), true_mat[order].astype(np.float32)


def fit_posthoc_ridge_readout(
    model: nn.Module,
    train_eval_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0, 1000.0),
    use_amp: bool = False,
) -> tuple[Ridge, float, float]:
    """Fit a linear Ridge probe from frozen predicted latent transitions to observable delta_raw."""
    Z_tr, y_tr = extract_latent_deltas(model, train_eval_loader, device, use_amp=use_amp)
    Z_va, y_va = extract_latent_deltas(model, val_loader, device, use_amp=use_amp)

    # Standardize latent features on train split only
    z_mean = Z_tr.mean(axis=0, keepdims=True)
    z_std = np.maximum(Z_tr.std(axis=0, keepdims=True), 1e-4)
    Z_tr_s = (Z_tr - z_mean) / z_std
    Z_va_s = (Z_va - z_mean) / z_std

    best_key = (-float("inf"), -float("inf"))
    best_reg: Ridge | None = None
    best_alpha = float(alphas[0])
    best_r = 0.0

    for alpha in alphas:
        reg = Ridge(alpha=float(alpha))
        reg.fit(Z_tr_s, y_tr)
        pred_va = reg.predict(Z_va_s).astype(np.float32)
        r = _sample_pearson_mean(pred_va, y_va)
        neg_mse = -float(np.mean((pred_va - y_va) ** 2))
        if (r, neg_mse) > best_key:
            best_key = (r, neg_mse)
            best_reg = reg
            best_alpha = float(alpha)
            best_r = r

    assert best_reg is not None
    # Attach scaler attributes for clean inference
    best_reg._bio_hjepa_z_mean = z_mean  # type: ignore[attr-defined]
    best_reg._bio_hjepa_z_std = z_std    # type: ignore[attr-defined]
    return best_reg, best_alpha, best_r


def predict_with_posthoc_ridge(
    model: nn.Module,
    ridge_probe: Ridge,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    Z, y_true = extract_latent_deltas(model, loader, device, use_amp=use_amp)
    z_mean = ridge_probe._bio_hjepa_z_mean  # type: ignore[attr-defined]
    z_std = ridge_probe._bio_hjepa_z_std    # type: ignore[attr-defined]
    Z_s = (Z - z_mean) / z_std
    return ridge_probe.predict(Z_s).astype(np.float32), y_true


def train_neural_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_cfg: dict[str, Any],
    device: torch.device,
    is_jepa: bool = True,
    use_posthoc_readout: bool = False,
    train_eval_loader: DataLoader | None = None,
) -> dict[str, Any]:
    """Train a neural perturbation model (BioHJEPA, FlatJEPA, or ActionMLPBaseline).

    Returns a dictionary containing:
        - `best_epoch`: int
        - `best_metric_name`: str
        - `best_metric_value`: float
        - `history`: list[dict]
        - `predict_fn`: Callable[[DataLoader], tuple[np.ndarray, np.ndarray]]
        - `posthoc_ridge_alpha`: float | None
    """
    model = model.to(device)
    epochs = int(train_cfg.get("epochs", 80))
    lr = float(train_cfg.get("lr", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    warmup_epochs = int(train_cfg.get("warmup_epochs", 5))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    ema_start = float(train_cfg.get("ema_start", 0.99))
    ema_end = float(train_cfg.get("ema_end", 0.999))
    patience = int(train_cfg.get("early_stopping_patience", 15))
    use_amp = bool(train_cfg.get("use_amp", True))
    ridge_alphas = train_cfg.get("ridge_alphas", [0.1, 1.0, 10.0, 100.0, 1000.0])

    amp_enabled, amp_dtype = _select_amp_dtype(device, use_amp)
    use_grad_scaler = bool(amp_enabled and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    def lr_lambda(epoch_idx: int) -> float:
        if warmup_epochs > 0 and epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(max(warmup_epochs, 1))
        progress = (epoch_idx - warmup_epochs) / float(max(epochs - warmup_epochs, 1))
        progress = min(max(progress, 0.0), 1.0)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    total_steps = max(epochs * max(len(train_loader), 1), 1)
    global_step = 0

    best_score = -float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: list[dict[str, float]] = []

    select_by_pearson = not use_posthoc_readout
    metric_name = "val_delta_pearson_r" if select_by_pearson else "val_neg_latent_loss"

    for epoch in range(epochs):
        model.train()
        train_totals: dict[str, float] = {}
        n_batches = 0

        for batch in train_loader:
            b = _move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)

            if amp_enabled and amp_dtype is not None:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    loss, loss_dict = model.compute_losses(b)
            else:
                loss, loss_dict = model.compute_losses(b)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss encountered at epoch {epoch + 1}: {loss_dict}")

            if use_grad_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)
                optimizer.step()

            if is_jepa and hasattr(model, "update_target_encoder"):
                m = _cosine_value(global_step, total_steps, ema_start, ema_end)
                model.update_target_encoder(m)

            global_step += 1
            n_batches += 1
            for k, v in loss_dict.items():
                train_totals[k] = train_totals.get(k, 0.0) + float(v)

        scheduler.step()

        avg_train = {f"train_{k}": v / max(n_batches, 1) for k, v in train_totals.items()}

        # --- Validation ---
        model.eval()
        val_totals: dict[str, float] = {}
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                b = _move_batch(batch, device)
                if amp_enabled and amp_dtype is not None:
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        _, loss_dict = model.compute_losses(b)
                else:
                    _, loss_dict = model.compute_losses(b)
                val_batches += 1
                for k, v in loss_dict.items():
                    val_totals[k] = val_totals.get(k, 0.0) + float(v)

        avg_val = {f"val_{k}": v / max(val_batches, 1) for k, v in val_totals.items()}

        if select_by_pearson:
            pred_va, true_va = predict_model_deltas(model, val_loader, device, use_amp=use_amp)
            val_r = _sample_pearson_mean(pred_va, true_va)
            score = val_r
            avg_val["val_delta_pearson_r"] = val_r
        else:
            latent_loss = avg_val.get("val_loss_pred", 0.0) + avg_val.get("val_loss_cons", 0.0)
            score = -latent_loss
            avg_val["val_neg_latent_loss"] = score

        rec = {"epoch": epoch + 1, "lr": float(optimizer.param_groups[0]["lr"]), **avg_train, **avg_val}
        history.append(rec)

        if score > best_score + 1e-6:
            best_score = score
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            logger.info("Early stopping at epoch %d (best epoch %d, %s=%.4f).", epoch + 1, best_epoch, metric_name, best_score)
            break

    model.load_state_dict(best_state)
    model.eval()

    posthoc_alpha: float | None = None
    if use_posthoc_readout:
        if train_eval_loader is None:
            raise ValueError("train_eval_loader is required when use_posthoc_readout=True.")
        ridge_probe, posthoc_alpha, probe_val_r = fit_posthoc_ridge_readout(
            model=model,
            train_eval_loader=train_eval_loader,
            val_loader=val_loader,
            device=device,
            alphas=ridge_alphas,
            use_amp=use_amp,
        )
        logger.info(
            "Fitted post-hoc frozen-latent Ridge readout: alpha=%.3g, val_delta_pearson_r=%.4f",
            posthoc_alpha,
            probe_val_r,
        )

        def predict_fn(loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
            return predict_with_posthoc_ridge(model, ridge_probe, loader, device, use_amp=use_amp)

    else:
        def predict_fn(loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
            return predict_model_deltas(model, loader, device, use_amp=use_amp)

    return {
        "best_epoch": int(best_epoch),
        "best_metric_name": metric_name,
        "best_metric_value": float(best_score),
        "history": history,
        "predict_fn": predict_fn,
        "posthoc_ridge_alpha": posthoc_alpha,
    }
