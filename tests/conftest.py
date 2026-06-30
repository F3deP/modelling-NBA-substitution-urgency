"""
Shared pytest fixtures.

Most tests run against a tiny SYNTHETIC pooled-data folder built in a tmp dir, so the
unit suite is fast and needs none of the shipped 129 MB tensor. The integration tests
(``-m weights``) use the real artifacts and skip automatically when they are absent.
"""

import json
import sys
from pathlib import Path

import pytest
import torch

# Make ``coachgen`` importable without installing the package (mirrors scripts/_bootstrap).
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from coachgen.constants import SUBS_MAX, TO_MAX  # noqa: E402


def build_pooled_folder(out_dir: Path, n_games: int = 6, periods: int = 4,
                        to_event_block: int | None = None,
                        sub_event_block: int | None = None) -> Path:
    """Write a minimal but valid pooled-data folder the dataset loaders accept.

    Optionally inject a single timeout/substitution event at a given block (a step in the
    cumulative feature), so horizon-target windowing can be checked exactly.
    Returns ``out_dir``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    G, T, P, B, Fe = n_games, 2, periods, 144, 10

    data = torch.zeros(G, T, P, B, Fe, dtype=torch.float16)
    mask = torch.ones(G, T, P, B, dtype=torch.bool)
    # One cumulative event = a step from 0 to 1 count at `block` (feat 2 = TOs, feat 3 = subs).
    if to_event_block is not None:
        data[:, :, :, to_event_block:, 2] = 1.0 / TO_MAX
    if sub_event_block is not None:
        data[:, :, :, sub_event_block:, 3] = 1.0 / SUBS_MAX

    manifest, game_meta = [], []
    for g in range(G):
        home_id = 1610612737 + g
        away_id = 1610612750 + g
        manifest.append(f"2024-01-{g + 1:02d}_{home_id}_VS_{away_id}")
        game_meta.append({
            "season": "2024-25", "home_id": home_id, "away_id": away_id,
            "home_coach": "H", "away_coach": "A",
            "home_coach_idx": (g % 3) + 1,   # 1..3
            "away_coach_idx": (g % 3) + 1,
        })
    name_to_idx = {"UNKNOWN": 0, "A": 1, "B": 2, "C": 3}
    idx_to_name = {"0": "UNKNOWN", "1": "A", "2": "B", "3": "C"}

    torch.save(data, out_dir / "season_data.pt")
    torch.save(mask, out_dir / "season_mask.pt")
    (out_dir / "manifest.json").write_text(json.dumps(manifest))
    (out_dir / "game_meta.json").write_text(json.dumps(game_meta))
    (out_dir / "coach_index.json").write_text(
        json.dumps({"name_to_idx": name_to_idx, "idx_to_name": idx_to_name}))
    return out_dir


@pytest.fixture
def pooled_folder(tmp_path):
    """A small valid pooled-data folder (no injected events)."""
    return build_pooled_folder(tmp_path / "pooled")


@pytest.fixture
def pooled_with_events(tmp_path):
    """Pooled folder with a TO event at block 40 and a sub event at block 80."""
    return build_pooled_folder(tmp_path / "pooled_ev",
                               to_event_block=40, sub_event_block=80)
