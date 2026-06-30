"""Tests for the cascade primitives (single-task)."""

import math

import pytest
import torch
from torch.utils.data import Subset

from coachgen.core import cascade_alarm, split_val_tune_test


def _logit_for_prob(p, n):
    """Two-class logits whose softmax class-1 probability is ~p."""
    z = math.log(p / (1 - p))
    return torch.tensor([[[0.0, z]]]).expand(1, n, 2).clone()


def test_cascade_requires_three_heads():
    two = [torch.randn(1, 3, 2), torch.randn(1, 3, 2)]
    with pytest.raises(ValueError):
        cascade_alarm(two)


def test_cascade_is_and_of_all_gates():
    hi = _logit_for_prob(0.9, 4)
    lo = _logit_for_prob(0.1, 4)
    # All heads high -> alarm everywhere under thresholds (0.3,0.4,0.5).
    alarm = cascade_alarm([hi, hi, hi], thresholds=(0.3, 0.4, 0.5))
    assert bool(alarm.all())
    # Short head (index 0) low -> the AND gate blocks the alarm everywhere.
    alarm2 = cascade_alarm([lo, hi, hi], thresholds=(0.3, 0.4, 0.5))
    assert not bool(alarm2.any())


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
    assert tune is val and test is val
