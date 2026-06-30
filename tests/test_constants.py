"""Sanity checks on the single-source-of-truth constants."""

from coachgen import constants as C


def test_normalization_constants_positive():
    for name in ("FOUL_MAX", "TO_MAX", "SUBS_MAX", "CTX_TO_MAX", "CTX_SUBS_MAX", "SCORE_MAX"):
        assert getattr(C, name) > 0, f"{name} must be positive"


def test_horizons_and_weights_aligned():
    assert len(C.DEFAULT_HORIZONS) == len(C.DEFAULT_HORIZON_WEIGHTS)
    assert C.DEFAULT_HORIZONS == sorted(C.DEFAULT_HORIZONS), "horizons must be ascending"


def test_horizon_weights_sum_to_one():
    assert abs(sum(C.DEFAULT_HORIZON_WEIGHTS) - 1.0) < 1e-9


def test_primary_is_middle_horizon():
    # The primary head is the median horizon (60 s) — relied on across the codebase.
    primary_idx = len(C.DEFAULT_HORIZONS) // 2
    assert C.DEFAULT_HORIZONS[primary_idx] == 12
