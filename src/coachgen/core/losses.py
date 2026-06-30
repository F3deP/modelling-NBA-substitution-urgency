"""
core.losses — focal cross-entropy and the multi-horizon loss.

Class imbalance is extreme (per 5-s block: TO ~0.67%, Sub ~2.15%), so every horizon
head is trained with Focal CE + inverse-frequency class weights. ``MultiHorizonLoss``
sums the per-horizon focal losses (weighted by ``horizon_weights``) and combines the TO
and Sub tasks with fixed scalar weights.

Note vs the original Model2.py: the homoscedastic ``log_vars`` task-weighting branch is
removed — the coach-general model uses fixed task weights (``to_task_weight`` /
``sub_task_weight``) so training aligns with the early-stopping criterion and the model
cannot suppress TO gradient when TO struggles.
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
    Weighted sum of Focal CE losses across all horizon heads.

    Loss per task (TO / Sub):
        L_task = sum_h( horizon_weight[h] * masked_mean(FocalCE_h) )

    Task combination (fixed weights):
        L_total = to_task_weight * L_TO + sub_task_weight * L_Sub
    """

    def __init__(self, horizons, horizon_weights=None, label_smoothing=0.05,
                 to_weights_list=None, sub_weights_list=None, gamma=2.0,
                 gamma_to=None, gamma_sub=None):
        super().__init__()
        H = len(horizons)
        if horizon_weights is None:
            horizon_weights = DEFAULT_HORIZON_WEIGHTS[:H]
        self.horizon_weights = horizon_weights

        nw = to_weights_list  or [None] * H
        sw = sub_weights_list or [None] * H

        g_to  = gamma if gamma_to  is None else gamma_to
        g_sub = gamma if gamma_sub is None else gamma_sub

        self.to_ces  = nn.ModuleList([
            FocalCELoss(g_to,  nw[i], label_smoothing) for i in range(H)
        ])
        self.sub_ces = nn.ModuleList([
            FocalCELoss(g_sub, sw[i], label_smoothing) for i in range(H)
        ])

    def forward(self, to_logits_list, sub_logits_list,
                to_targets, sub_targets, mask,
                to_task_weight=1.0, sub_task_weight=1.0):
        """
        Args:
            to_targets      : [B, S, H]
            sub_targets     : [B, S, H]
            to_task_weight  : fixed scalar weight for the TO task loss
            sub_task_weight : fixed scalar weight for the Sub task loss
        """
        mask_f = mask.float()
        valid  = mask_f.sum() + 1e-8
        B, S   = mask.shape

        l_to  = 0.0
        l_sub = 0.0
        terms = {}

        for h_i, (w, to_ce, sub_ce) in enumerate(
            zip(self.horizon_weights, self.to_ces, self.sub_ces)
        ):
            tl  = to_logits_list[h_i]   # [B, S, 2]
            sl  = sub_logits_list[h_i]
            tt  = to_targets[..., h_i]  # [B, S]
            st  = sub_targets[..., h_i]

            lt = (to_ce( tl.view(-1, 2), tt.view(-1)).view(B, S) * mask_f).sum() / valid
            ls = (sub_ce(sl.view(-1, 2), st.view(-1)).view(B, S) * mask_f).sum() / valid

            l_to  = l_to  + w * lt
            l_sub = l_sub + w * ls
            terms[f"loss_to_h{h_i}"]  = lt.item()
            terms[f"loss_sub_h{h_i}"] = ls.item()

        if isinstance(l_to, torch.Tensor):
            terms["loss_to"]  = l_to.item()
            terms["loss_sub"] = l_sub.item()
        else:
            terms["loss_to"]  = 0.0
            terms["loss_sub"] = 0.0

        total = to_task_weight * l_to + sub_task_weight * l_sub
        return total, terms
