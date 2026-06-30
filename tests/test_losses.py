"""Tests for the focal / multi-horizon substitution loss."""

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
    logits = torch.tensor([[5.0, -5.0]])   # very confident class 0
    target = torch.tensor([0])
    focal = FocalCELoss(gamma=2.0)(logits, target)
    ce = torch.nn.functional.cross_entropy(logits, target, reduction="none")
    assert focal.item() < ce.item()


def _dummy_batch(H=3, B=2, S=5):
    sub_logits = [torch.randn(B, S, 2, requires_grad=True) for _ in range(H)]
    sub_t = torch.randint(0, 2, (B, S, H))
    mask = torch.ones(B, S)
    return sub_logits, sub_t, mask


def test_multihorizon_loss_finite_and_reports_terms():
    horizons = [3, 12, 24]
    crit = MultiHorizonLoss(horizons=horizons)
    sub_l, sub_t, mask = _dummy_batch(H=len(horizons))
    total, terms = crit(sub_l, sub_t, mask)
    assert torch.isfinite(total)
    assert total.requires_grad
    assert "loss_sub" in terms
    for h in range(len(horizons)):
        assert f"loss_sub_h{h}" in terms


def test_class_weights_change_loss():
    horizons = [3, 12, 24]
    sub_l, sub_t, mask = _dummy_batch(H=len(horizons))
    plain = MultiHorizonLoss(horizons=horizons)
    weighted = MultiHorizonLoss(
        horizons=horizons,
        weights_list=[torch.tensor([0.05, 0.95]) for _ in horizons],
    )
    lp, _ = plain(sub_l, sub_t, mask)
    lw, _ = weighted(sub_l, sub_t, mask)
    assert lp.item() != lw.item()
