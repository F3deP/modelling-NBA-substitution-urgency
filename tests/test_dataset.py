"""Data-contract tests for the sub-only dataset layer (synthetic pooled folder)."""

import os

import torch

from coachgen.constants import DEFAULT_HORIZONS
from coachgen.core import CoachHorizonDataset
from coachgen.data import CoachGeneralDataset, load_coach_index


def _base_dataset(folder, period_idx=0):
    return CoachHorizonDataset(
        os.path.join(folder, "season_data.pt"),
        os.path.join(folder, "season_mask.pt"),
        os.path.join(folder, "manifest.json"),
        period_idx,
    )


def test_base_dataset_shapes(pooled_folder):
    ds = _base_dataset(pooled_folder)
    x, sc, sub_t, mask, length, idx = ds[0]
    H = len(DEFAULT_HORIZONS)
    assert x.shape == (143, 11), "11 GRU inputs (incl. TO counts as inputs) over 143 blocks"
    assert sc.shape == (4,), "4-D static context"
    assert sub_t.shape == (143, H)
    assert mask.shape == (143,)
    assert int(length) >= 1


def test_targets_are_binary(pooled_folder):
    ds = _base_dataset(pooled_folder)
    _, _, sub_t, *_ = ds[0]
    assert set(torch.unique(sub_t).tolist()) <= {0, 1}


def test_horizon_window_targets_exact(pooled_with_events):
    # Sub event injected at block 80. For the primary horizon H=12, block t is positive
    # iff a sub falls in (t, t+12]  ->  t in [68, 79].
    ds = _base_dataset(pooled_with_events)
    primary = len(DEFAULT_HORIZONS) // 2          # H=12
    _, _, sub_t, _, _, _ = ds[0]
    assert sub_t[75, primary] == 1                # inside the window
    assert sub_t[68, primary] == 1                # window start
    assert sub_t[79, primary] == 1                # window end
    assert sub_t[67, primary] == 0                # just before the window
    assert sub_t[10, primary] == 0                # well before the event
    assert sub_t[90, primary] == 0                # after the event already happened


def test_coach_general_returns_7_tuple_and_aligns_coach(pooled_folder):
    ds = CoachGeneralDataset(str(pooled_folder), 0)
    item = ds[0]
    assert len(item) == 7, "coach_idx inserted after static_context (sub-only: no TO target)"
    x, sc, coach_idx, sub_t, mask, length, idx = item
    assert x.shape == (143, 11) and sc.shape == (4,)
    # Sequences are date-ordered, two teams per game; index 0 = game0 home slot (coach idx 1).
    assert int(ds.coach_indices[0]) == 1
    assert int(coach_idx) == 1


def test_load_coach_index(pooled_folder):
    name_to_idx, idx_to_name, n = load_coach_index(str(pooled_folder))
    assert name_to_idx["UNKNOWN"] == 0
    assert n == len(name_to_idx)
    assert idx_to_name[0] == "UNKNOWN"
