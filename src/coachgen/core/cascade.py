"""
core.cascade — generic 3-head cascade primitives.

``cascade_alarm`` is the pyramid filter (long head gates medium gates short) for one task;
``split_val_tune_test`` splits a validation Subset chronologically so cascade thresholds are
SELECTED on a different set than they are REPORTED on (leakage fix). The substitution-specific
cascade driver (tuning grid, evaluation, funnel plots) lives in ``model.cascade_infer``.
"""

import torch.nn.functional as F
from torch.utils.data import Subset


def split_val_tune_test(val_dataset, tune_frac=0.5, min_each=2):
    """
    Split a validation Subset chronologically into (tune, test) Subsets.

    Cascade/threshold hyper-parameters (θ_long, θ_med, θ_short) must be SELECTED on
    a different set than the one they are REPORTED on — otherwise the reported F1 is
    optimistically biased (the operating point was chosen on the same data it scores).

    Returns (val_tune, val_test). If the val set is too small to give each side
    `min_each` sequences, returns (val_dataset, val_dataset) and prints a WARNING so
    the caller knows the resulting metrics are tune-on-test (biased).
    """
    indices = list(val_dataset.indices)
    n       = len(indices)
    n_tune  = int(round(tune_frac * n))

    if n_tune < min_each or (n - n_tune) < min_each:
        print(f"[TuneTest] WARNING: val set too small (n={n}) to split safely "
              f"-> tuning and reporting on the SAME set (metrics optimistically biased).")
        return val_dataset, val_dataset

    base       = val_dataset.dataset
    val_tune   = Subset(base, indices[:n_tune])
    val_test   = Subset(base, indices[n_tune:])
    print(f"[TuneTest] val split -> tune={len(val_tune)}  test={len(val_test)} "
          f"(chronological)")
    return val_tune, val_test


def cascade_alarm(logits_list, thresholds=(0.3, 0.4, 0.5)):
    """
    Pyramid cascade filter for one task: H=24 gates H=12, which gates H=3.

    For horizons=[3, 12, 24]:
        logits_list[0] = H=3  (short)
        logits_list[1] = H=12 (medium / primary)
        logits_list[2] = H=24 (long)

    Args:
        logits_list : list of 3 tensors, each [B, S, 2]
        thresholds  : (θ_long, θ_med, θ_short)

    Returns:
        alarm : BoolTensor [B, S]  — fires only where all three gates pass
    """
    if len(logits_list) != 3:
        raise ValueError("cascade_alarm requires exactly 3 heads (len(horizons)==3)")
    theta_L, theta_M, theta_S = thresholds
    p = [F.softmax(l, dim=-1)[..., 1] for l in logits_list]
    return (p[2] > theta_L) & (p[1] > theta_M) & (p[0] > theta_S)
