"""Tests for the cascade primitives."""

import pytest
import torch
from torch.utils.data import Subset

from coachgen.core import cascade_inference, split_val_tune_test


def _logit_for_prob(p, n):
    """Two-class logits whose softmax class-1 probability is ~p."""
    import math
    z = math.log(p / (1 - p))
    return torch.tensor([[[0.0, z]]] * 1).expand(1, n, 2).clone()


def test_cascade_requires_three_heads():
    two = [torch.randn(1, 3, 2), torch.randn(1, 3, 2)]
    with pytest.raises(ValueError):
        cascade_inference(two, two)


def test_cascade_is_and_of_all_gates():
    # head probs: long=0.9, med=0.9, short=0.9 -> alarm where all exceed thresholds.
    hi = _logit_for_prob(0.9, 4)
    lo = _logit_for_prob(0.1, 4)
    # All high -> all alarm True under thresholds (0.3,0.4,0.5).
    to_alarm, _ = cascade_inference([hi, hi, hi], [hi, hi, hi], thresholds=(0.3, 0.4, 0.5))
    assert bool(to_alarm.all())
    # If the SHORT head (index 0) is low, the AND gate blocks the alarm everywhere.
    to_alarm2, _ = cascade_inference([lo, hi, hi], [lo, hi, hi], thresholds=(0.3, 0.4, 0.5))
    assert not bool(to_alarm2.any())


def test_split_val_tune_test_chronological():
    base = list(range(10))
    val = Subset(base, list(range(10)))
    tune, test = split_val_tune_test(val, tune_frac=0.5)
    assert list(tune.indices) == list(range(5))
    assert list(test.indices) == list(range(5, 10))


def test_split_warns_and_returns_same_when_too_small():
    base = list(range(2))
    val = Subset(base, [0, 1])
    tune, test = split_val_tune_test(val, tune_frac=0.5, min_each=2)
    # Too small to split safely -> both sides are the original (documented behaviour).
    assert tune is val and test is val
