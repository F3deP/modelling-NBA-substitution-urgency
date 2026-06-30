"""Reusable model-core primitives.

Model/task building blocks (dataset, focal multi-horizon loss, metrics, cascade) for the
single-task substitution model — the coach-general model in ``coachgen.model`` composes them.
"""

from .cascade import cascade_alarm, split_val_tune_test
from .dataset import CoachHorizonDataset
from .losses import FocalCELoss, MultiHorizonLoss
from .metrics import compute_horizon_metrics, compute_horizon_metrics_multi

__all__ = [
    "CoachHorizonDataset",
    "FocalCELoss",
    "MultiHorizonLoss",
    "compute_horizon_metrics",
    "compute_horizon_metrics_multi",
    "cascade_alarm",
    "split_val_tune_test",
]
