"""Tests for the per-horizon classification metrics."""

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
    m = compute_horizon_metrics(logits, logits, targets, targets, mask)
    # metrics carry a 1e-8 epsilon to avoid div-by-zero, so compare with tolerance.
    assert m["to_f1"] == pytest.approx(1.0, abs=1e-6)
    assert m["to_prec"] == pytest.approx(1.0, abs=1e-6)
    assert m["to_rec"] == pytest.approx(1.0, abs=1e-6)


def test_known_confusion_values():
    # targets: 3 positives. preds hit 2 of them (TP=2, FN=1) and 1 false alarm (FP=1).
    targets = torch.tensor([1, 1, 1, 0, 0])
    preds = torch.tensor([1, 1, 0, 1, 0])
    mask = torch.ones_like(targets)
    m = compute_horizon_metrics(_logits_for(preds.tolist()),
                                _logits_for(preds.tolist()),
                                targets, targets, mask)
    assert abs(m["to_prec"] - 2 / 3) < 1e-6      # TP/(TP+FP) = 2/3
    assert abs(m["to_rec"] - 2 / 3) < 1e-6       # TP/(TP+FN) = 2/3
    assert abs(m["to_f1"] - 2 / 3) < 1e-6


def test_mask_excludes_blocks():
    targets = torch.tensor([1, 1])
    preds = torch.tensor([1, 0])
    mask = torch.tensor([1, 0])   # second block masked out
    m = compute_horizon_metrics(_logits_for(preds.tolist()),
                                _logits_for(preds.tolist()),
                                targets, targets, mask)
    assert m["to_rec"] == 1.0     # only the (correct) first block counts


def test_multi_surfaces_primary_and_per_head_keys():
    H, B, S = 3, 2, 4
    to_l = [torch.randn(B, S, 2) for _ in range(H)]
    sub_l = [torch.randn(B, S, 2) for _ in range(H)]
    to_t = torch.randint(0, 2, (B, S, H))
    sub_t = torch.randint(0, 2, (B, S, H))
    mask = torch.ones(B, S)
    out = compute_horizon_metrics_multi(to_l, sub_l, to_t, sub_t, mask)
    assert "to_f1" in out and "sub_f1" in out          # primary, unprefixed
    for h in range(H):
        assert f"h{h}_to_f1" in out and f"h{h}_sub_f1" in out
