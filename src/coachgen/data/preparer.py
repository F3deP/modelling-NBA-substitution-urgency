"""
data.preparer — build the model tensor from per-game parquet files.

``ModelDataPreparer`` reads the ``processed_actions.parquet`` produced by
``data.reader`` and emits the fixed-resolution tensor
``(games, 2 teams, periods, 144 blocks, 10 features)`` plus the coach attribution
side-files. ``get_multi_season_tensors`` / ``save_multi_season_data`` produce the
pooled multi-season dataset the coach-general model trains on.

Normalization constants live in ``coachgen.constants`` (single source of truth,
shared with the read path).
"""

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from ..constants import CTX_SUBS_MAX, CTX_TO_MAX, FOUL_MAX, SCORE_MAX, SUBS_MAX, TO_MAX


class ModelDataPreparer:
    def __init__(self, root_path: Path):
        self.root_path = root_path

    def identify_home_away(self, df: pd.DataFrame):
        """Scans dataframe to find the first team to score."""
        score_home = pd.to_numeric(df['scoreHome'], errors='coerce').fillna(0)
        score_away = pd.to_numeric(df['scoreAway'], errors='coerce').fillna(0)
        scoring_events = df[(score_home > 0) | (score_away > 0)]

        if scoring_events.empty:
            unique_teams = df['teamId'].dropna().unique()
            return {tid: "Unknown" for tid in unique_teams}

        first_event = scoring_events.iloc[0]
        scoring_team_id = first_event['teamId']
        all_team_ids = df['teamId'].dropna().unique()

        if first_event['scoreHome'] > 0:
            mapping = {scoring_team_id: 0}
            other_teams = [t for t in all_team_ids if t != scoring_team_id]
            if other_teams: mapping[other_teams[0]] = 1
        else:
            mapping = {scoring_team_id: 1}
            other_teams = [t for t in all_team_ids if t != scoring_team_id]
            if other_teams: mapping[other_teams[0]] = 0

        return mapping

    def _collect_season(self, season_folder, desc="Processing Games"):
        """Build (game_data_list, game_mask_list, game_metadata) for ONE season folder.

        No z-normalization here — it is applied globally by the caller so that single-
        and multi-season builds share one per-game code path.
        """
        season_path = Path(season_folder)
        game_folders = [f for f in season_path.iterdir() if f.is_dir() and f.name.startswith('g')]
        game_folders.sort(key=lambda x: int(x.name[-4:]))

        game_data_list = []
        game_mask_list = []
        game_metadata = []

        for game_folder in tqdm(game_folders, desc=desc):
            parquet_path = game_folder / "processed_actions.parquet"
            if not parquet_path.exists():
                continue

            df = pd.read_parquet(parquet_path)
            if df.empty:
                continue
            raw_time = df['timeActual'].iloc[0]
            game_date = raw_time.split('T')[0]

            df['scoreHome'] = pd.to_numeric(df['scoreHome'], errors='coerce').fillna(0).astype(int)
            df['scoreAway'] = pd.to_numeric(df['scoreAway'], errors='coerce').fillna(0).astype(int)
            df['clock_float'] = pd.to_numeric(df['clock_float'], errors='coerce').fillna(0.0)

            team_map = self.identify_home_away(df)
            home_id = [tid for tid, role in team_map.items() if role == 0][0]
            away_id = [tid for tid, role in team_map.items() if role == 1][0]

            # Cross-period carryover accumulators (reset only between games)
            game_timeouts = {tid: 0 for tid in team_map.keys()}
            game_subs_cumulative = {tid: 0 for tid in team_map.keys()}

            game_structure = defaultdict(lambda: {0: None, 1: None})
            mask_structure = defaultdict(lambda: {0: None, 1: None})
            game_metadata.append(f"{game_date}_{home_id}_VS_{away_id}")

            unique_periods = sorted(df['period'].unique())

            for p in unique_periods:
                assert p >= 1, (
                    f"Game folder contains period={p} which is invalid. "
                    f"Check the parquet source data for game {game_folder.name}."
                )
                p_data = df[df['period'] == p].copy()
                if p_data.empty:
                    continue

                is_regular = p_data['periodType'].iloc[0] == 'REGULAR'
                max_seconds = 720 if is_regular else 300
                num_blocks = 144 if is_regular else 60

                p_data['elapsed_sec'] = (max_seconds - p_data['clock_float']).round().astype(int)
                p_data['elapsed_sec'] = p_data['elapsed_sec'].clip(0, max_seconds - 1)

                score_at_sec = p_data.groupby('elapsed_sec')[['scoreHome', 'scoreAway']].last().reindex(range(max_seconds))
                if pd.isna(score_at_sec.iloc[0]['scoreHome']):
                    score_at_sec.iloc[0] = [p_data['scoreHome'].iloc[0], p_data['scoreAway'].iloc[0]]
                score_at_sec.ffill(inplace=True)

                h_score = score_at_sec['scoreHome'].values
                a_score = score_at_sec['scoreAway'].values

                # ── Pass 1: compute per-second arrays for BOTH teams independently ──
                team_arrays = {}
                for team_id, team_idx in team_map.items():
                    team_p_data = p_data[p_data['teamId'] == team_id]

                    # Cumulative fouls
                    foul_events = team_p_data[team_p_data['actionType'] == 'foul']
                    foul_series = np.zeros(max_seconds, dtype=np.float32)
                    if not foul_events.empty:
                        for sec, count in foul_events.groupby('elapsed_sec').size().items():
                            foul_series[sec] = count
                    sec_fouls = np.cumsum(foul_series)

                    # Cumulative local timeouts (period-local; cross-period baseline applied later)
                    timeout_events = team_p_data[team_p_data['actionType'] == 'timeout']
                    timeout_series = np.zeros(max_seconds, dtype=np.float32)
                    if not timeout_events.empty:
                        for sec, count in timeout_events.groupby('elapsed_sec').size().items():
                            timeout_series[sec] = count
                    local_timeouts_sec = np.cumsum(timeout_series)

                    # Cumulative local subs — each sub event appears twice (one row per player).
                    # BUG FIX: round() before integer conversion to avoid half-count truncation
                    # when an odd number of sub rows appears due to data anomalies.
                    sub_events = team_p_data[team_p_data['actionType'] == 'substitution']
                    sub_series = np.zeros(max_seconds, dtype=np.float32)
                    if not sub_events.empty:
                        for sec, count in (sub_events.groupby('elapsed_sec').size() / 2.0).items():
                            sub_series[sec] = round(count)
                    local_subs_sec = np.cumsum(sub_series)

                    team_arrays[team_idx] = {
                        'sec_fouls':        sec_fouls,
                        'local_timeouts_sec': local_timeouts_sec,
                        'local_subs_sec':   local_subs_sec,
                    }

                # Snapshot pre-period carryover baselines for BOTH teams before either is updated.
                # This ensures opp_baseline reads the correct value regardless of iteration order.
                period_baselines = {
                    team_idx: {
                        'to':   float(game_timeouts[team_id]),
                        'subs': float(game_subs_cumulative[team_id]),
                    }
                    for team_id, team_idx in team_map.items()
                }

                # ── Pass 2: build 10-feature grids using cross-referenced arrays ──
                for team_id, team_idx in team_map.items():
                    # 10 features per block:
                    # [0] delta_score       — raw (z-normed later by _apply_z_score_normalization)
                    # [1] this_fouls        — normalized by FOUL_MAX
                    # [2] this_TOs_local    — cumulative within period, normalized by TO_MAX
                    # [3] this_subs_local   — cumulative within period, normalized by SUBS_MAX
                    # [4] static context carrier:
                    #       block 0: this pre-period cum_TOs  / CTX_TO_MAX
                    #       block 1: this pre-period cum_subs / CTX_SUBS_MAX
                    #       block 2: opp  pre-period cum_TOs  / CTX_TO_MAX
                    #       block 3: opp  pre-period cum_subs / CTX_SUBS_MAX
                    #       blocks 4+: 0
                    # [5] score_this        — this team's cumulative game score / SCORE_MAX
                    # [6] score_opp         — opponent's cumulative game score  / SCORE_MAX
                    # [7] opp_fouls         — normalized by FOUL_MAX
                    # [8] opp_TOs_local     — normalized by TO_MAX
                    # [9] opp_subs_local    — normalized by SUBS_MAX
                    opp_idx = 1 - team_idx
                    ta = team_arrays[team_idx]
                    oa = team_arrays[opp_idx]

                    score_this_arr = h_score if team_idx == 0 else a_score
                    score_opp_arr  = a_score if team_idx == 0 else h_score
                    sec_delta      = score_this_arr - score_opp_arr

                    this_bl = period_baselines[team_idx]
                    opp_bl  = period_baselines[opp_idx]

                    grid = np.zeros((144, 10), dtype=np.float32)
                    mask = np.zeros(144, dtype=np.bool_)
                    mask[:num_blocks] = True

                    for b_idx in range(num_blocks):
                        end_sec = b_idx * 5 + 4

                        grid[b_idx, 0] = sec_delta[end_sec]
                        grid[b_idx, 1] = ta['sec_fouls'][end_sec]        / FOUL_MAX
                        grid[b_idx, 2] = ta['local_timeouts_sec'][end_sec] / TO_MAX
                        grid[b_idx, 3] = ta['local_subs_sec'][end_sec]   / SUBS_MAX

                        if b_idx == 0:
                            grid[b_idx, 4] = this_bl['to']   / CTX_TO_MAX
                        elif b_idx == 1:
                            grid[b_idx, 4] = this_bl['subs'] / CTX_SUBS_MAX
                        elif b_idx == 2:
                            grid[b_idx, 4] = opp_bl['to']    / CTX_TO_MAX
                        elif b_idx == 3:
                            grid[b_idx, 4] = opp_bl['subs']  / CTX_SUBS_MAX

                        grid[b_idx, 5] = score_this_arr[end_sec] / SCORE_MAX
                        grid[b_idx, 6] = score_opp_arr[end_sec]  / SCORE_MAX
                        grid[b_idx, 7] = oa['sec_fouls'][end_sec]        / FOUL_MAX
                        grid[b_idx, 8] = oa['local_timeouts_sec'][end_sec] / TO_MAX
                        grid[b_idx, 9] = oa['local_subs_sec'][end_sec]   / SUBS_MAX

                    # Update cross-period carryover for the next period
                    game_timeouts[team_id]       += int(round(ta['local_timeouts_sec'][-1]))
                    game_subs_cumulative[team_id] += int(round(ta['local_subs_sec'][-1]))

                    game_structure[p][team_idx] = grid
                    mask_structure[p][team_idx] = mask

            game_data_list.append(game_structure)
            game_mask_list.append(mask_structure)

        return game_data_list, game_mask_list, game_metadata

    def _znorm_and_format(self, game_data_list, game_mask_list, game_metadata):
        """Shared tail: date-ordered train-only z-norm of feature 0, then tensorise."""
        # LEAKAGE FIX (A): the model splits train/val on the *date* ordering (see
        # CoachHorizonDataset, which sorts the manifest by date). Taking the first 80%
        # of the build order would mix validation games into the normalization stats,
        # so we order by date and take the first 80% of THAT — pooled across seasons
        # for the multi-season build (seasons don't overlap, so this stays chronological).
        date_order = sorted(
            range(len(game_data_list)),
            key=lambda i: game_metadata[i].split('_')[0],   # 'YYYY-MM-DD' sorts chronologically
        )
        train_cutoff = int(len(date_order) * 0.8)
        train_idx    = date_order[:train_cutoff] if train_cutoff > 0 else date_order
        train_games_for_stats = [game_data_list[i] for i in train_idx]
        score_mean, score_std = self.compute_score_stats(train_games_for_stats)
        self._apply_z_score_normalization(game_data_list, score_mean, score_std)

        self._norm_stats = {
            "score_mean":   score_mean,
            "score_std":    score_std,
            "train_cutoff": train_cutoff,
            "n_games":      len(game_data_list),
            "split":        "date_chronological_first_0.80",
        }
        return self._format_to_tensor(game_data_list, game_mask_list)

    def get_substitution_tensors(self, season_folder: str):
        """Single-season tensor build (backward compatible)."""
        start_time = time.time()
        gdl, gml, gmeta = self._collect_season(season_folder)
        tensor, mask_tensor = self._znorm_and_format(gdl, gml, gmeta)
        print(f"\nPreparation complete! Total time: {time.time() - start_time:.2f} seconds.")
        return tensor, mask_tensor, gmeta

    def get_multi_season_tensors(self, season_folders, folder_to_season=None,
                                 coach_map=None, coach_index=None):
        """
        Pool multiple season folders into ONE tensor, tagging each game with its season
        and (home/away) coach embedding index.

        Args:
            season_folders  : list of season folder paths (e.g. [.../rs22023, .../rs22024]).
            folder_to_season : {folder_basename: season_str}. Defaults to CoachData map.
            coach_map        : season->team_id->{coach_name,...} (from coaches.load_coach_map).
            coach_index      : name->idx dict (from coaches.build_coach_index). 0 = UNKNOWN.

        Returns:
            tensor, mask_tensor, game_metadata (list[str]), game_meta (list[dict])
            where game_meta[i] = {season, home_id, away_id,
                                  home_coach, away_coach, home_coach_idx, away_coach_idx}.
        """
        start_time = time.time()
        if folder_to_season is None:
            from .coaches import SEASON_FOLDER_TO_SEASON
            folder_to_season = SEASON_FOLDER_TO_SEASON

        gdl, gml, gmeta, seasons = [], [], [], []
        for folder in season_folders:
            name = Path(folder).name
            season = folder_to_season.get(name, name)
            a, b, c = self._collect_season(folder, desc=f"Processing {name} ({season})")
            gdl += a; gml += b; gmeta += c
            seasons += [season] * len(c)
            print(f"  [{name}] {len(c)} games -> season {season}")

        tensor, mask_tensor = self._znorm_and_format(gdl, gml, gmeta)
        game_meta = self._build_game_meta(gmeta, seasons, coach_map, coach_index)
        print(f"\nMulti-season build complete! {len(gmeta)} games, "
              f"{time.time() - start_time:.1f}s")
        return tensor, mask_tensor, gmeta, game_meta

    def _build_game_meta(self, game_metadata, seasons, coach_map, coach_index):
        """Per-game coach attribution from the metadata string + coach map/index."""
        # coach_index may be the (name_to_idx, idx_to_name) tuple or just name_to_idx.
        name_to_idx = coach_index[0] if isinstance(coach_index, tuple) else coach_index

        def lookup(season, team_id):
            name = None
            if coach_map is not None:
                entry = coach_map.get(str(season), {}).get(str(team_id))
                if entry is not None:
                    name = entry["coach_name"] if isinstance(entry, dict) else entry
            idx = 0
            if name is not None and name_to_idx is not None:
                idx = name_to_idx.get(name, 0)
            return name, idx

        meta = []
        for s, key in zip(seasons, game_metadata):
            # key format: "YYYY-MM-DD_<home_id>_VS_<away_id>"
            parts = key.split('_')
            home_id = int(float(parts[1]))
            away_id = int(float(parts[3]))
            hn, hi = lookup(s, home_id)
            an, ai = lookup(s, away_id)
            meta.append({"season": s, "home_id": home_id, "away_id": away_id,
                         "home_coach": hn, "away_coach": an,
                         "home_coach_idx": hi, "away_coach_idx": ai})
        return meta

    def _format_to_tensor(self, game_data_list, game_mask_list):
        num_games = len(game_data_list)
        all_max_periods = [max(g.keys()) if g else 0 for g in game_data_list]
        max_periods = min(max(all_max_periods), 10)

        tensor = torch.zeros((num_games, 2, max_periods, 144, 10), dtype=torch.float16)
        mask_tensor = torch.zeros((num_games, 2, max_periods, 144), dtype=torch.bool)

        for g_idx, game_struct in enumerate(game_data_list):
            mask_struct = game_mask_list[g_idx]
            for p_num, teams_dict in game_struct.items():
                if 1 <= p_num <= max_periods:
                    for team_idx, data in teams_dict.items():
                        if data is not None:
                            tensor[g_idx, team_idx, p_num-1, :, :] = torch.tensor(data, dtype=torch.float16)
                            mask_tensor[g_idx, team_idx, p_num-1, :] = torch.tensor(mask_struct[p_num][team_idx], dtype=torch.bool)

        return tensor, mask_tensor

    def save_season_data(self, tensor, mask_tensor, metadata, output_path: Path):
        output_path.mkdir(parents=True, exist_ok=True)
        torch.save(tensor, output_path / "season_data.pt")
        torch.save(mask_tensor, output_path / "season_mask.pt")
        with open(output_path / "manifest.json", "w") as f:
            json.dump(metadata, f)
        # Auditable normalization stats (LEAKAGE FIX A). Kept in a separate file so
        # manifest.json stays a plain list (the dataset loader depends on that shape).
        if hasattr(self, "_norm_stats"):
            with open(output_path / "norm_stats.json", "w") as f:
                json.dump(self._norm_stats, f, indent=2)
            print(f"[Norm] score_mean={self._norm_stats['score_mean']:.4f} "
                  f"score_std={self._norm_stats['score_std']:.4f} "
                  f"(train={self._norm_stats['train_cutoff']}/"
                  f"{self._norm_stats['n_games']} games, date-ordered)")

    def save_multi_season_data(self, tensor, mask_tensor, metadata, game_meta,
                               coach_index, output_path: Path):
        """Save the pooled multi-season tensor + the coach attribution side-files.

        Writes (in output_path):
            season_data.pt / season_mask.pt / manifest.json / norm_stats.json  (as usual)
            game_meta.json    — list[dict] aligned to manifest: season + coach indices/names
            coach_index.json  — {name_to_idx, idx_to_name} for the embedding layer
        """
        self.save_season_data(tensor, mask_tensor, metadata, output_path)
        with open(output_path / "game_meta.json", "w") as f:
            json.dump(game_meta, f)
        name_to_idx, idx_to_name = coach_index
        with open(output_path / "coach_index.json", "w") as f:
            json.dump({"name_to_idx": name_to_idx, "idx_to_name": idx_to_name}, f, indent=2)
        n_coaches = len(name_to_idx)
        n_unknown = sum(1 for m in game_meta
                        if m["home_coach_idx"] == 0 or m["away_coach_idx"] == 0)
        print(f"[MultiSave] {len(metadata)} games | {n_coaches} coach indices "
              f"(incl. UNKNOWN) | {n_unknown} games with an UNKNOWN-coach side")

    def compute_score_stats(self, game_data_list):
        all_scores = []
        for game_struct in game_data_list:
            for p_num, teams_dict in game_struct.items():
                for team_idx, grid in teams_dict.items():
                    if grid is not None:
                        assert p_num >= 1
                        num_blocks = 144 if p_num <= 4 else 60
                        all_scores.extend(grid[:num_blocks, 0].tolist())

        if not all_scores:
            return 0.0, 1.0

        global_mean = float(np.mean(all_scores))
        global_std = float(np.std(all_scores))
        if global_std == 0:
            global_std = 1.0

        print("\n--- Global Score Stats Computed ---")
        print(f"Mean Delta Score: {global_mean:.4f}")
        print(f"Std Dev Delta Score: {global_std:.4f}")
        print("-----------------------------------")

        return global_mean, global_std

    def _apply_z_score_normalization(self, game_data_list, mean, std):
        """Applies Z-score normalization to feature 0 (delta score) only.
        Features 1-3 are already normalized to [0,1] by domain constants at build time."""
        for game_struct in game_data_list:
            for p_num, teams_dict in game_struct.items():
                for team_idx, grid in teams_dict.items():
                    if grid is not None:
                        assert p_num >= 1
                        num_blocks = 144 if p_num <= 4 else 60
                        grid[:num_blocks, 0] = (grid[:num_blocks, 0] - mean) / std
