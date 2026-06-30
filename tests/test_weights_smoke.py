"""
Integration smoke test against the SHIPPED artifacts (pooled tensor + trained weights).

Marked ``weights`` and skipped automatically when the artifacts are not present, so the
unit suite still runs in a clean checkout / CI without the large files.

Run explicitly with:  pytest -m weights
"""

import pytest
import torch

from coachgen.config import DATA_DIR, DEFAULT_RUN_NAME, OUTPUTS_DIR, SAVED_MODELS_DIR

pytestmark = pytest.mark.weights

_TENSOR = DATA_DIR / "season_data.pt"
_WEIGHTS_Q1 = SAVED_MODELS_DIR / "coach_general" / f"coach_general_{DEFAULT_RUN_NAME}_period_0.pt"

_have_artifacts = _TENSOR.exists() and _WEIGHTS_Q1.exists()
skip_reason = "shipped tensor/weights not present"


@pytest.mark.skipif(not _have_artifacts, reason=skip_reason)
def test_load_and_forward_real_model():
    from coachgen.core import compute_horizon_metrics_multi
    from coachgen.model import load_trained_coach_general

    model, ds, vidx, device = load_trained_coach_general(
        str(DATA_DIR), 0, output_dir=str(OUTPUTS_DIR), run_name=DEFAULT_RUN_NAME)
    assert len(vidx) > 0

    x, sc, cidx, to_t, sub_t, mask, length, _ = ds[vidx[0]]
    with torch.no_grad():
        to_ll, sub_ll, _ = model(
            x.unsqueeze(0).float(), torch.tensor([length]),
            sc.unsqueeze(0).float(), cidx.unsqueeze(0))
    assert len(to_ll) == 3
    blen = to_ll[0].size(1)
    m = compute_horizon_metrics_multi(
        to_ll, sub_ll, to_t[:blen].unsqueeze(0),
        sub_t[:blen].unsqueeze(0), mask[:blen].unsqueeze(0))
    # Sanity: every metric is a valid score in [0, 1].
    for k, v in m.items():
        assert 0.0 <= v <= 1.0, f"{k}={v} out of range"
