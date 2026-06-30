"""Data pipeline: scrape → read → prepare → attribute coaches → dataset.

Flow::

    scraper.NBAScraper      play-by-play JSON  -> raw_actions.csv (per game)
    reader.Reader           raw_actions.csv    -> processed_actions.parquet
    preparer.ModelDataPreparer  parquet        -> pooled tensor + side-files
    coaches                 curated coach attribution (name -> stable embedding id)
    dataset.CoachGeneralDataset  pooled tensor + coach ids -> training samples
"""

from .dataset import CoachGeneralDataset, load_coach_index

__all__ = ["CoachGeneralDataset", "load_coach_index"]
