"""Tests for the focal / multi-horizon losses."""

import torch

from coachgen.core import FocalCELoss, MultiHorizonLoss


def test_focal_reduces_to_ce_when_gamma_zero():
    torch.manual_seed(0)
    logits = torch.randn(8, 2)
    targets = torch.randint(0, 2, (8,))
    focal = FocalCELoss(gamma=0.0)(logits, targets)
    ce = torch.nn.functional.cross_entropy(logits, targets, reduction="none")
    assert torch.allclose(focal, ce, atol=1e-6)


def test_focal_downweights_easy_examples():
    # A confident-correct prediction should get a much smaller focal loss than plain CE.
    logits = torch.tensor([[5.0, -5.0]])   # very confident class 0
    target = torch.tensor([0])
    focal = FocalCELoss(gamma=2.0)(logits, target)
    ce = torch.nn.functional.cross_entropy(logits, target, reduction="none")
    assert focal.item() < ce.item()


def _dummy_batch(H=3, B=2, S=5):
    to_logits = [torch.randn(B, S, 2, requires_grad=True) for _ in range(H)]
    sub_logits = [torch.randn(B, S, 2, requires_grad=True) for _ in range(H)]
    to_t = torch.randint(0, 2, (B, S, H))
    sub_t = torch.randint(0, 2, (B, S, H))
    mask = torch.ones(B, S)
    return to_logits, sub_logits, to_t, sub_t, mask


def test_multihorizon_loss_finite_and_reports_terms():
    horizons = [3, 12, 24]
    crit = MultiHorizonLoss(horizons=horizons)
    to_l, sub_l, to_t, sub_t, mask = _dummy_batch(H=len(horizons))
    total, terms = crit(to_l, sub_l, to_t, sub_t, mask)
    assert torch.isfinite(total)
    assert total.requires_grad
    for key in ("loss_to", "loss_sub"):
        assert key in terms
    for h in range(len(horizons)):
        assert f"loss_to_h{h}" in terms and f"loss_sub_h{h}" in terms


def test_task_weights_scale_total():
    horizons = [3, 12, 24]
    crit = MultiHorizonLoss(horizons=horizons)
    to_l, sub_l, to_t, sub_t, mask = _dummy_batch(H=len(horizons))
    base, _ = crit(to_l, sub_l, to_t, sub_t, mask, to_task_weight=1.0, sub_task_weight=1.0)
    heavy, _ = crit(to_l, sub_l, to_t, sub_t, mask, to_task_weight=3.0, sub_task_weight=1.0)
    # Raising the TO task weight can only increase the (non-negative) combined loss.
    assert heavy.item() >= base.item()
