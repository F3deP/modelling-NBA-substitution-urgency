"""Reusable model-core primitives extracted from the original monolith.

These are model/task building blocks (dataset, losses, metrics, cascade) with no
coach-specific logic — the coach-general model in ``coachgen.model`` composes them.
"""

from .cascade import cascade_inference, split_val_tune_test
from .dataset import CoachHorizonDataset
from .losses import FocalCELoss, MultiHorizonLoss
from .metrics import compute_horizon_metrics, compute_horizon_metrics_multi

__all__ = [
    "CoachHorizonDataset",
    "FocalCELoss",
    "MultiHorizonLoss",
    "compute_horizon_metrics",
    "compute_horizon_metrics_multi",
    "cascade_inference",
    "split_val_tune_test",
]
