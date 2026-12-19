"""Model definitions for Bio-HJEPA Experiment 1."""

from bio_hjepa.models.baselines import (
    ActionMLPBaseline,
    CellLineMeanEffectBaseline,
    GlobalMeanEffectBaseline,
    NoChangeBaseline,
    RidgeDeltaBaseline,
    compute_matched_mlp_hidden_dim,
)
from bio_hjepa.models.bio_hjepa import BioHJEPA
from bio_hjepa.models.components import (
    ActionEncoder,
    FiLMResidualBlock,
    MaskedGeneToPathway,
    PathwayToCell,
    VICRegLoss,
    update_ema,
)
from bio_hjepa.models.flat_jepa import FlatJEPA, compute_matched_flat_hidden_dim

__all__ = [
    "ActionEncoder",
    "ActionMLPBaseline",
    "BioHJEPA",
    "CellLineMeanEffectBaseline",
    "FiLMResidualBlock",
    "FlatJEPA",
    "GlobalMeanEffectBaseline",
    "MaskedGeneToPathway",
    "NoChangeBaseline",
    "PathwayToCell",
    "RidgeDeltaBaseline",
    "VICRegLoss",
    "compute_matched_flat_hidden_dim",
    "compute_matched_mlp_hidden_dim",
    "update_ema",
]
