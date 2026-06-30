"""
core.losses — focal cross-entropy and the multi-horizon substitution loss.

Substitutions are imbalanced (per 5-s block ~2.15% positive), so every horizon head is
trained with Focal CE + inverse-frequency class weights. ``MultiHorizonLoss`` sums the
per-horizon focal losses, weighted by ``horizon_weights``.

Single-task (substitutions only): the timeout task and its homoscedastic/fixed task-weight
combination were removed — there is one task, so there is nothing to weigh against it.
"""

import torch
import torch.nn as nn

from ..constants import DEFAULT_HORIZON_WEIGHTS


class FocalCELoss(nn.Module):
    """FL(p_t) = (1 - p_t)^gamma * CE.  Returns per-element losses."""
    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.0):
        super().__init__()
        self.gamma   = gamma
        self.base_ce = nn.CrossEntropyLoss(
            weight=weight, reduction='none', label_smoothing=label_smoothing
        )

    def forward(self, logits, targets):
        ce  = self.base_ce(logits, targets)
        p_t = torch.exp(-ce)
        return (1.0 - p_t) ** self.gamma * ce


class MultiHorizonLoss(nn.Module):
    """
    Weighted sum of Focal CE losses across all substitution horizon heads:

        L = sum_h( horizon_weight[h] * masked_mean(FocalCE_h) )
    """

    def __init__(self, horizons, horizon_weights=None, label_smoothing=0.05,
                 weights_list=None, gamma=2.0):
        super().__init__()
        H = len(horizons)
        if horizon_weights is None:
            horizon_weights = DEFAULT_HORIZON_WEIGHTS[:H]
        self.horizon_weights = horizon_weights

        w = weights_list or [None] * H
        self.sub_ces = nn.ModuleList([
            FocalCELoss(gamma, w[i], label_smoothing) for i in range(H)
        ])

    def forward(self, sub_logits_list, sub_targets, mask):
        """
        Args:
            sub_logits_list : list[H] of [B, S, 2] logits
            sub_targets     : [B, S, H]
            mask            : [B, S]
        Returns (total_loss, terms) where terms["loss_sub"] is the (logged) scalar loss.
        """
        mask_f = mask.float()
        valid  = mask_f.sum() + 1e-8
        B, S   = mask.shape

        l_sub = 0.0
        terms = {}
        for h_i, (hw, sub_ce) in enumerate(zip(self.horizon_weights, self.sub_ces)):
            sl = sub_logits_list[h_i]   # [B, S, 2]
            st = sub_targets[..., h_i]  # [B, S]
            ls = (sub_ce(sl.view(-1, 2), st.view(-1)).view(B, S) * mask_f).sum() / valid
            l_sub = l_sub + hw * ls
            terms[f"loss_sub_h{h_i}"] = ls.item()

        terms["loss_sub"] = l_sub.item() if isinstance(l_sub, torch.Tensor) else 0.0
        return l_sub, terms
