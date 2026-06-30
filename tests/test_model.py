"""Tests for the CoachGeneralGRU (sub-only) and a 1-step training loop."""

import torch

from coachgen.constants import DEFAULT_HORIZONS
from coachgen.model import CoachGeneralGRU


def _forward(model, B=2, S=10):
    x = torch.randn(B, S, 11)
    lengths = torch.full((B,), S, dtype=torch.long)
    static = torch.randn(B, 4)
    coach_idx = torch.tensor([1, 2])
    return model(x, lengths, static, coach_idx)


def test_forward_shapes():
    H = len(DEFAULT_HORIZONS)
    model = CoachGeneralGRU(n_coaches=4, horizons=DEFAULT_HORIZONS)
    sub_logits, h_n = _forward(model)
    assert len(sub_logits) == H
    for head in sub_logits:
        assert head.shape[-1] == 2          # binary head
        assert head.shape[0] == 2           # batch
    assert h_n.shape == (model.num_layers, 2, model.hidden_size)


def test_model_is_sub_only():
    model = CoachGeneralGRU(n_coaches=4, horizons=DEFAULT_HORIZONS)
    assert hasattr(model, "subs_heads")
    assert not hasattr(model, "timeout_heads"), "timeouts are no longer a prediction target"


def test_primary_idx_is_median():
    model = CoachGeneralGRU(n_coaches=4, horizons=[3, 12, 24])
    assert model.primary_idx == 1


def test_one_training_step_reduces_loss():
    from coachgen.core import MultiHorizonLoss
    torch.manual_seed(0)
    H = len(DEFAULT_HORIZONS)
    model = CoachGeneralGRU(n_coaches=4, horizons=DEFAULT_HORIZONS)
    crit = MultiHorizonLoss(horizons=DEFAULT_HORIZONS)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)

    B, S = 4, 12
    x = torch.randn(B, S, 11)
    lengths = torch.full((B,), S, dtype=torch.long)
    static = torch.randn(B, 4)
    coach_idx = torch.tensor([1, 2, 3, 0])
    sub_t = torch.randint(0, 2, (B, S, H))
    mask = torch.ones(B, S)

    losses = []
    for _ in range(5):
        sub_l, _ = model(x, lengths, static, coach_idx)
        blen = sub_l[0].size(1)
        loss, _ = crit(sub_l, sub_t[:, :blen], mask[:, :blen])
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0], "loss should decrease over a few steps on fixed data"
