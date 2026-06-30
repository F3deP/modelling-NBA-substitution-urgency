"""
data.reader — CSV → parquet ingestion.

Converts each game's scraped ``raw_actions.csv`` into a typed, cached
``processed_actions.parquet`` (parsing the ``PT12M00.00S`` clock string into a float
of seconds remaining, and downcasting object columns to category). Parquet is written
once and reused on subsequent runs, so re-processing a season is cheap.

Downstream: ``data.preparer`` reads the parquet to build the model tensor.
"""

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..config import RAW_DATA_DIR


@dataclass
class ReaderConfig:
    root_path: str = field(default_factory=lambda: str(RAW_DATA_DIR))


class Reader:

    def __init__(self, config: ReaderConfig = None):
        self.root_path = Path((config or ReaderConfig()).root_path)

    def select_season(self):
        seasons = [d for d in self.root_path.iterdir() if d.is_dir()]
        for idx, season in enumerate(seasons):
            print(f"{idx}: {season.name}")
        choice = int(input("Select season index: "))
        return seasons[choice]

    def convert_clock_to_float(self, df: pd.DataFrame):
        """
        Translates 'PT12M00.00S' format into a float representing minutes remaining.
        """
        clock_series = df['clock'].str.extract(r'PT(\d+)M(\d+\.\d+)S')
        minutes = clock_series[0].astype(float)
        seconds = clock_series[1].astype(float)

        df['clock_float'] = minutes * 60 + seconds
        return df

    def process_game(self, csv_path: Path):
        parquet_path = csv_path.with_name("processed_actions.parquet")

        # Condition: Check if Parquet exists, if not, load CSV and save Parquet
        if parquet_path.exists():
            print(f"--- Loading Parquet: {csv_path.parent.name} ---")
            df = pd.read_parquet(parquet_path)
        else:
            print(f"--- Processing CSV: {csv_path.parent.name} ---")
            df = pd.read_csv(csv_path)
            df = self.convert_clock_to_float(df)
            print(f"Missing clock values: {df['clock_float'].isna().sum()}")
            # Smart Type Optimization: convert objects to category
            for col in df.select_dtypes(include=['object']).columns:
                df[col] = df[col].astype('category')

            # Save to Parquet to avoid future processing
            df.to_parquet(parquet_path, index=False)

    def run(self, mode: str = "season", test_game_folder: str = None):
        """
        mode: 'season' to run all games, 'test' to run one specific game.
        """
        if mode == "test" and test_game_folder:
            game_path = Path(test_game_folder)
            if game_path.exists():
                self.process_game(game_path / "raw_actions.csv")
            else:
                print(f"Error: {test_game_folder} not found.")
        else:
            season_path = self.select_season()
            game_folders = [d for d in season_path.iterdir() if d.is_dir() and d.name.startswith('g')]
            for folder in game_folders:
                csv_path = folder / "raw_actions.csv"
                if csv_path.exists():
                    self.process_game(csv_path)
