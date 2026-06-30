"""
core.dataset — the horizon-window dataset.

``CoachHorizonDataset`` turns the pooled per-game tensor into multi-horizon binary
targets (one label per horizon: "does a TO/sub occur within the next H blocks?").
It is the base class the coach-general dataset extends with per-sequence coach ids.

Extracted unchanged from the original Model2.py so behaviour is identical; the only
edit is the import path for the normalization/horizon constants.
"""

import json
from datetime import datetime

import torch
from torch.utils.data import Dataset

from ..constants import DEFAULT_HORIZONS, SUBS_MAX, TO_MAX


class CoachHorizonDataset(Dataset):
    """
    Horizon-window dataset with multi-horizon binary targets.

    __getitem__ returns a 7-tuple:
        x              [S=143, 11]      — 9 per-block features + time_in_period + score_momentum
        static_context [4]              — pre-period cumulative TO/sub context (this + opp)
        to_targets     [S, num_horizons] long  — binary label per horizon
        sub_targets    [S, num_horizons] long
        y_mask         [S]              — valid block mask
        length         scalar int
        idx            scalar int       — dataset index
    """

    def __init__(self, tensor_path, mask_path, manifest_path, period_idx,
                 horizons=None, date_limit=None, target_team_id=None,
                 train_split=0.8):
        # Accept single int for backward compat
        if horizons is None:
            horizons = DEFAULT_HORIZONS
        if isinstance(horizons, int):
            horizons = [horizons]
        self.horizons = list(horizons)

        with open(manifest_path) as f:
            manifest = json.load(f)

        full_tensor = torch.load(tensor_path, weights_only=True)
        full_mask   = torch.load(mask_path,   weights_only=True)

        valid_data, valid_masks, self.game_keys = [], [], []

        indexed_manifest = list(enumerate(manifest))
        indexed_manifest.sort(
            key=lambda x: datetime.strptime(x[1].split('_')[0], '%Y-%m-%d')
        )

        for idx, filename in indexed_manifest:
            parts     = filename.split('_')
            game_date = datetime.strptime(parts[0], '%Y-%m-%d')
            home_id   = int(float(parts[1]))
            away_id   = int(float(parts[3]))

            if date_limit and game_date > datetime.strptime(date_limit, '%Y-%m-%d'):
                continue

            teams_to_process = []
            if target_team_id is not None:
                if target_team_id == home_id:
                    teams_to_process.append(0)
                elif target_team_id == away_id:
                    teams_to_process.append(1)
            else:
                teams_to_process = [0, 1]

            for team_idx in teams_to_process:
                game_slice = full_tensor[idx, team_idx, period_idx, :, :]
                mask_slice = full_mask[idx, team_idx, period_idx, :]
                if mask_slice.sum() >= 2:
                    valid_data.append(game_slice)
                    valid_masks.append(mask_slice)
                    self.game_keys.append(f"{filename}_team_{team_idx}")

        if len(valid_data) == 0:
            raise ValueError(f"No valid data for period_idx={period_idx}.")

        self.data    = torch.stack(valid_data)
        self.mask    = torch.stack(valid_masks)
        valid_trans  = (self.mask[:, :-1] * self.mask[:, 1:])
        self.lengths = torch.clamp(valid_trans.sum(dim=1).int(), min=1)

        # LEAKAGE FIX (B): positive rates and the class weights derived from them
        # must be computed on the TRAIN split only. Sequences are date-ordered, and
        # training takes the first `train_split` fraction as train, so the first
        # `_stats_n` sequences here are exactly the training games.
        self.train_split = train_split
        self._stats_n    = max(1, int(train_split * len(self.data)))
        self._build_cache()
        self._compute_distributions(period_idx)

    # ------------------------------------------------------------------
    def _build_cache(self):
        """Pre-compute all __getitem__ tensors in one vectorised pass.

        Eliminates per-sample tensor allocations (linspace, zeros, cat, arange) from
        the DataLoader hot path.  Memory cost: ~100 MB for 7380 sequences.
        """
        N = len(self.data)          # total sequences
        S = self.data.shape[1] - 1  # 143 blocks

        # ── x: 9 per-block features + time_in_period + score_momentum → [N, S, 11] ─
        x_base   = self.data[:, :-1, :][:, :, [0, 1, 2, 3, 5, 6, 7, 8, 9]].float()
        time_col = torch.linspace(0.0, 1.0, S).view(1, S, 1).expand(N, S, 1)
        delta    = x_base[:, :, 0]
        momentum = torch.zeros(N, S)
        momentum[:, 6:] = delta[:, 6:] - delta[:, :-6]
        self._x_cache  = torch.cat([x_base, time_col.contiguous(), momentum.unsqueeze(-1)], dim=2)

        # ── static context: feat[4] at blocks 0-3 → [N, 4] ──────────────────────
        self._sc_cache = self.data[:, [0, 1, 2, 3], 4].float()

        # ── horizon targets → [N, S, H] ──────────────────────────────────────────
        raw_to  = (self.data[:, :, 2].float() * TO_MAX).round().long()   # [N, S+1]
        raw_sub = (self.data[:, :, 3].float() * SUBS_MAX).round().long() # [N, S+1]
        H = len(self.horizons)
        self._to_cache  = torch.zeros(N, S, H, dtype=torch.long)
        self._sub_cache = torch.zeros(N, S, H, dtype=torch.long)
        for h_i, h in enumerate(self.horizons):
            end_idx = torch.clamp(torch.arange(S) + h, max=S)
            self._to_cache[:,  :, h_i] = ((raw_to[:,  end_idx] - raw_to[:,  :S]) > 0).long()
            self._sub_cache[:, :, h_i] = ((raw_sub[:, end_idx] - raw_sub[:, :S]) > 0).long()

        # ── valid-block mask shifted by 1 → [N, S] ───────────────────────────────
        self._mask_cache = self.mask[:, 1:]

    # ------------------------------------------------------------------
    def _compute_distributions(self, period_idx):
        """Compute per-horizon positive rates (TRAIN split only) and print summary.

        Uses the pre-built _to_cache / _sub_cache tensors instead of a per-sample Python
        loop — vectorised tensor ops replace O(N*H) iterations, cutting dataset init time
        by ~5-10x for large N.
        """
        H       = len(self.horizons)
        n_stats = getattr(self, "_stats_n", len(self.data))
        S       = self.data.shape[1] - 1  # 143 blocks

        # Length-based validity mask for the train split [n_stats, S]
        arange_s = torch.arange(S, dtype=torch.long)
        seq_mask = arange_s.unsqueeze(0) < self.lengths[:n_stats].unsqueeze(1)
        total    = seq_mask.float().sum().item() + 1e-8

        # Masked sums from pre-built cache: positive labels per horizon
        mask_f      = seq_mask.float().unsqueeze(-1)                               # [n_stats, S, 1]
        to_pos_all  = (self._to_cache[:n_stats].float()  * mask_f).sum(dim=[0, 1])  # [H]
        sub_pos_all = (self._sub_cache[:n_stats].float() * mask_f).sum(dim=[0, 1])  # [H]

        self._to_pos_rates  = []
        self._sub_pos_rates = []

        print(f"\n{'='*65}")
        print(f"  CoachHorizonDataset — Period {period_idx+1} | "
              f"horizons={self.horizons}")
        print(f"  {len(self.data)} sequences total  |  stats on first {n_stats} "
              f"(train split)  |  targets [S, {H}]")
        print(f"{'='*65}")

        for h_i, h in enumerate(self.horizons):
            to_pos  = int(to_pos_all[h_i].item())
            sub_pos = int(sub_pos_all[h_i].item())
            to_neg  = int(total - to_pos)
            sub_neg = int(total - sub_pos)
            to_tot  = to_pos + to_neg + 1e-8
            sub_tot = sub_pos + sub_neg + 1e-8

            self._to_pos_rates.append(to_pos  / to_tot)
            self._sub_pos_rates.append(sub_pos / sub_tot)

            marker = " <- primary" if h_i == len(self.horizons) // 2 else ""
            print(f"  H={h:>3} ({h*5:>3}s){marker}")
            print(f"    TO   pos={to_pos:>6,} ({100*to_pos/to_tot:5.1f}%)  "
                  f"neg={to_neg:>6,} ({100*to_neg/to_tot:5.1f}%)")
            print(f"    Sub  pos={sub_pos:>6,} ({100*sub_pos/sub_tot:5.1f}%)  "
                  f"neg={sub_neg:>6,} ({100*sub_neg/sub_tot:5.1f}%)")
        print(f"{'='*65}\n")

    # ------------------------------------------------------------------
    def compute_class_weights(self):
        """
        Returns (to_weights_list, sub_weights_list) — one [2] tensor per horizon.
        weight[0] = pos_rate (small, for majority neg)
        weight[1] = neg_rate (large, for minority pos)
        """
        to_w_list, sub_w_list = [], []
        print("[Weights] Per-horizon class weights:")
        for h_i, h in enumerate(self.horizons):
            to_pr  = self._to_pos_rates[h_i]
            sub_pr = self._sub_pos_rates[h_i]
            to_w   = torch.tensor([to_pr,  1.0 - to_pr])
            sub_w  = torch.tensor([sub_pr, 1.0 - sub_pr])
            to_w_list.append(to_w)
            sub_w_list.append(sub_w)
            print(f"  H={h:>3}: TO  neg={to_w[0]:.3f}  pos={to_w[1]:.3f} | "
                  f"Sub neg={sub_w[0]:.3f}  pos={sub_w[1]:.3f}")
        return to_w_list, sub_w_list

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return (self._x_cache[idx], self._sc_cache[idx],
                self._to_cache[idx], self._sub_cache[idx],
                self._mask_cache[idx], self.lengths[idx], idx)
