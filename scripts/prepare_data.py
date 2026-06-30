"""
Build the pooled multi-season tensor (Tier B: 10 features) from raw parquet games.

Pipeline: data/raw/rs<season>/g<id>/raw_actions.csv  --reader-->  processed_actions.parquet
          --preparer-->  data/game_results_multi4/{season_data.pt, season_mask.pt,
          manifest.json, norm_stats.json, game_meta.json, coach_index.json}

By default it processes every ``rs*`` folder found under data/raw/. Run scripts/scrape.py
first to populate data/raw/.

    python scripts/prepare_data.py
    python scripts/prepare_data.py --seasons rs22023 rs22024 rs22025
"""

import argparse

import _bootstrap  # noqa: F401
from coachgen.config import DATA_DIR, RAW_DATA_DIR
from coachgen.data.coaches import build_coach_index, load_coach_map
from coachgen.data.preparer import ModelDataPreparer
from coachgen.data.reader import Reader


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seasons", nargs="+", default=None,
                    help="rs* folder names under data/raw/ (default: all found)")
    ap.add_argument("--skip-reader", action="store_true",
                    help="assume processed_actions.parquet already exists; skip CSV->parquet")
    args = ap.parse_args()

    if args.seasons:
        season_dirs = [RAW_DATA_DIR / s for s in args.seasons]
    else:
        season_dirs = sorted(d for d in RAW_DATA_DIR.glob("rs*") if d.is_dir())
    if not season_dirs:
        raise FileNotFoundError(
            f"No rs* season folders under {RAW_DATA_DIR}. Run scripts/scrape.py first.")
    print(f"[prepare] seasons: {[d.name for d in season_dirs]}")

    # 1) CSV -> parquet for every game (idempotent; cached).
    if not args.skip_reader:
        reader = Reader()
        for season_dir in season_dirs:
            for game_dir in sorted(d for d in season_dir.iterdir() if d.is_dir()):
                csv_path = game_dir / "raw_actions.csv"
                if csv_path.exists():
                    reader.process_game(csv_path)

    # 2) Build the pooled tensor + coach side-files.
    coach_map   = load_coach_map()
    coach_index = build_coach_index(coach_map)
    preparer    = ModelDataPreparer(root_path=season_dirs[0])
    tensor, mask_tensor, metadata, game_meta = preparer.get_multi_season_tensors(
        season_folders=[str(d) for d in season_dirs],
        coach_map=coach_map, coach_index=coach_index,
    )
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    preparer.save_multi_season_data(tensor, mask_tensor, metadata, game_meta,
                                    coach_index, DATA_DIR)
    print(f"[prepare] saved -> {DATA_DIR}  shape={tuple(tensor.shape)}  games={len(metadata)}")


if __name__ == "__main__":
    main()
