"""
data.dataset — the coach-general dataset.

``CoachGeneralDataset`` is ``core.CoachHorizonDataset`` over the POOLED multi-season
tensor, augmented with a per-sequence coach embedding index (home-coach for team slot 0,
away-coach for slot 1). Its ``__getitem__`` returns an 8-tuple — the base 7-tuple with
``coach_idx`` inserted after ``static_context``.
"""

import json
import os

import torch

from ..core.dataset import CoachHorizonDataset


class CoachGeneralDataset(CoachHorizonDataset):
    """
    CoachHorizonDataset over the POOLED multi-season tensor, plus a coach embedding
    index per sequence (home-coach for team slot 0, away-coach for slot 1).

    __getitem__ returns an 8-tuple (adds coach_idx after static_context):
        x, static_context, coach_idx, to_targets, sub_targets, y_mask, length, idx
    """

    def __init__(self, data_folder, period_idx, horizons=None,
                 target_team_id=None, train_split=0.8):
        manifest_path = os.path.join(data_folder, "manifest.json")
        super().__init__(
            os.path.join(data_folder, "season_data.pt"),
            os.path.join(data_folder, "season_mask.pt"),
            manifest_path, period_idx,
            horizons=horizons, target_team_id=target_team_id, train_split=train_split,
        )
        # Align coach indices with self.game_keys via filename -> game_meta entry.
        with open(manifest_path) as f:
            manifest = json.load(f)
        with open(os.path.join(data_folder, "game_meta.json")) as f:
            game_meta = json.load(f)
        fn2meta = {fn: m for fn, m in zip(manifest, game_meta)}

        self.coach_indices = []
        for key in self.game_keys:
            filename, slot = key.rsplit("_team_", 1)
            m = fn2meta.get(filename, {})
            self.coach_indices.append(
                int(m.get("home_coach_idx", 0)) if slot == "0"
                else int(m.get("away_coach_idx", 0))
            )
        self.coach_indices = torch.tensor(self.coach_indices, dtype=torch.long)

        n_unknown = int((self.coach_indices == 0).sum())
        print(f"  [CoachGeneral] {len(self.coach_indices)} sequences | "
              f"{len(set(self.coach_indices.tolist()))} distinct coaches | "
              f"{n_unknown} UNKNOWN")

    def __getitem__(self, idx):
        x, sc, to_t, sub_t, y_mask, length, i = super().__getitem__(idx)
        return x, sc, self.coach_indices[idx], to_t, sub_t, y_mask, length, i


def load_coach_index(data_folder):
    """Return (name_to_idx, idx_to_name, n_coaches) from coach_index.json."""
    with open(os.path.join(data_folder, "coach_index.json")) as f:
        ci = json.load(f)
    name_to_idx = ci["name_to_idx"]
    idx_to_name = {int(k): v for k, v in ci["idx_to_name"].items()}
    return name_to_idx, idx_to_name, len(name_to_idx)
