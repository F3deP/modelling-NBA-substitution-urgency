"""Tests for the per-horizon substitution metrics."""

import pytest
import torch

from coachgen.core import compute_horizon_metrics, compute_horizon_metrics_multi


def _logits_for(preds):
    """Build [N,2] logits that argmax to the given 0/1 predictions."""
    out = torch.zeros(len(preds), 2)
    for i, p in enumerate(preds):
        out[i, int(p)] = 10.0
    return out


def test_perfect_prediction_gives_f1_one():
    targets = torch.tensor([0, 1, 1, 0, 1])
    logits = _logits_for(targets.tolist())
    mask = torch.ones_like(targets)
    m = compute_horizon_metrics(logits, targets, mask)
    assert m["sub_f1"] == pytest.approx(1.0, abs=1e-6)
    assert m["sub_prec"] == pytest.approx(1.0, abs=1e-6)
    assert m["sub_rec"] == pytest.approx(1.0, abs=1e-6)


def test_known_confusion_values():
    # targets: 3 positives. preds hit 2 (TP=2, FN=1) and 1 false alarm (FP=1).
    targets = torch.tensor([1, 1, 1, 0, 0])
    preds = torch.tensor([1, 1, 0, 1, 0])
    mask = torch.ones_like(targets)
    m = compute_horizon_metrics(_logits_for(preds.tolist()), targets, mask)
    assert abs(m["sub_prec"] - 2 / 3) < 1e-6
    assert abs(m["sub_rec"] - 2 / 3) < 1e-6
    assert abs(m["sub_f1"] - 2 / 3) < 1e-6


def test_mask_excludes_blocks():
    targets = torch.tensor([1, 1])
    preds = torch.tensor([1, 0])
    mask = torch.tensor([1, 0])   # second block masked out
    m = compute_horizon_metrics(_logits_for(preds.tolist()), targets, mask)
    assert m["sub_rec"] == 1.0


def test_multi_surfaces_primary_and_per_head_keys():
    H, B, S = 3, 2, 4
    sub_l = [torch.randn(B, S, 2) for _ in range(H)]
    sub_t = torch.randint(0, 2, (B, S, H))
    mask = torch.ones(B, S)
    out = compute_horizon_metrics_multi(sub_l, sub_t, mask)
    assert "sub_f1" in out          # primary, unprefixed
    for h in range(H):
        assert f"h{h}_sub_f1" in out
