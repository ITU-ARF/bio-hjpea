"""PyTorch Dataset wrapper for paired pseudobulk perturbation profiles."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


class PerturbationDataset(Dataset):
    """Returns matched control/treated expression pairs, action descriptors, and raw deltas."""

    def __init__(
        self,
        x_ctrl_norm: np.ndarray,
        x_treat_norm: np.ndarray,
        x_ctrl_raw: np.ndarray,
        delta_raw: np.ndarray,
        drug_fps: np.ndarray,
        log_dose_norm: np.ndarray,
        ctrl_keys: Sequence[tuple[str, str]] | None = None,
        ctrl_pool_norm: Mapping[tuple[str, str], np.ndarray] | None = None,
        augment_control: bool = False,
        seed: int = 0,
    ) -> None:
        self.x_ctrl_norm = np.asarray(x_ctrl_norm, dtype=np.float32)
        self.x_treat_norm = np.asarray(x_treat_norm, dtype=np.float32)
        self.x_ctrl_raw = np.asarray(x_ctrl_raw, dtype=np.float32)
        self.delta_raw = np.asarray(delta_raw, dtype=np.float32)
        self.drug_fps = np.asarray(drug_fps, dtype=np.float32)
        self.log_dose_norm = np.asarray(log_dose_norm, dtype=np.float32).reshape(-1, 1)

        self.ctrl_keys = list(ctrl_keys) if ctrl_keys is not None else None
        self.ctrl_pool_norm = ctrl_pool_norm
        self.augment_control = bool(
            augment_control and self.ctrl_keys is not None and self.ctrl_pool_norm is not None
        )
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return int(self.x_ctrl_norm.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.augment_control and self.ctrl_keys is not None and self.ctrl_pool_norm is not None:
            pool = self.ctrl_pool_norm.get(self.ctrl_keys[idx])
            if pool is not None and len(pool) > 1:
                pick = int(self._rng.integers(0, len(pool)))
                x_ctrl_n = pool[pick]
            else:
                x_ctrl_n = self.x_ctrl_norm[idx]
        else:
            x_ctrl_n = self.x_ctrl_norm[idx]

        return {
            "x_ctrl_norm": torch.from_numpy(x_ctrl_n),
            "x_treat_norm": torch.from_numpy(self.x_treat_norm[idx]),
            "x_ctrl_raw": torch.from_numpy(self.x_ctrl_raw[idx]),
            "delta_raw": torch.from_numpy(self.delta_raw[idx]),
            "drug_fp": torch.from_numpy(self.drug_fps[idx]),
            "log_dose_norm": torch.from_numpy(self.log_dose_norm[idx]),
            "idx": torch.tensor(idx, dtype=torch.long),
        }
