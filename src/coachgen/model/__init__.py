"""The coach-general model: architecture, training, inference and cascade.

- ``coach_general``  CoachGeneralGRU + training drivers + load-only inference plots
- ``cascade_infer``  coarse→fine cascade tuning/evaluation/funnel plots (post-processing)
"""

from .cascade_infer import run_coach_general_cascade
from .coach_general import (
    CoachGeneralGRU,
    load_trained_coach_general,
    plot_coach_general_control_scores,
    plot_coach_general_full_game,
    plot_coach_general_history,
    plot_coach_general_period_predictions,
    train_coach_general,
    train_coach_general_all_periods,
)

__all__ = [
    "CoachGeneralGRU",
    "train_coach_general",
    "train_coach_general_all_periods",
    "load_trained_coach_general",
    "plot_coach_general_full_game",
    "plot_coach_general_period_predictions",
    "plot_coach_general_history",
    "plot_coach_general_control_scores",
    "run_coach_general_cascade",
]
