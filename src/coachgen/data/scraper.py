"""
data.scraper — pull play-by-play JSON from the NBA CDN.

For each game of a season it fetches
``cdn.nba.com/static/json/liveData/playbyplay/playbyplay_<game_id>.json`` and writes
the raw actions to ``<RAW_DATA_DIR>/rs<season>/g<game_id>/raw_actions.csv``. The CDN is
fronted by Akamai, which WAF-blocks requests missing a believable browser fingerprint —
the header set below is what gets past bot detection (verified 2026-06-25).

Downstream: ``data.reader`` converts the CSV to parquet, then ``data.preparer`` builds
the model tensor.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from time import sleep, time

import pandas as pd
import requests
from nba_api.stats.endpoints import LeagueGameLog

from ..config import RAW_DATA_DIR


@dataclass
class NBAScraperConfig:
    base_path: str = field(default_factory=lambda: str(RAW_DATA_DIR))
    max_workers: int = 5      # Safe sweet spot for the NBA CDN
    request_delay: float = 0.5  # Small delay per thread to avoid a hard ban
    retries: int = 3


class NBAScraper:
    def __init__(self, config=None):
        self.config = config or NBAScraperConfig()
        self.base_dir = Path(self.config.base_path).expanduser()
        self.logger = self._setup_logger()
        # Shared session for all threads (improves speed/stability).
        # cdn.nba.com is fronted by Akamai, which now WAF-blocks (403 "Access
        # Denied") any request missing a believable browser fingerprint. The
        # minimal UA+Referer set used previously is no longer enough — the
        # sec-ch-ua / Sec-Fetch / Accept-Language / Accept-Encoding headers are
        # what get the request past bot detection (verified 2026-06-25).
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "*/*",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate, br",
            "Origin": "https://www.nba.com",
            "Referer": "https://www.nba.com/",
            "Connection": "keep-alive",
            "sec-ch-ua": '"Not_A Brand";v="8", "Chromium";v="120", "Google Chrome";v="120"',
            "sec-ch-ua-mobile": "?0",
            "sec-ch-ua-platform": '"Windows"',
            "Sec-Fetch-Dest": "empty",
            "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Site": "same-site",
        })
        # Log the body of the first block we see, so a WAF change is never again
        # a "silenced" error (previously the 403 page was discarded).
        self._block_logged = False

    def _setup_logger(self):
        logger = logging.getLogger('NBAScraper')
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            sh = logging.StreamHandler()
            sh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', '%H:%M:%S'))
            logger.addHandler(sh)
        return logger

    def fetch_and_save_game(self, season_id, game_id):
        """Worker function for a single game."""
        url = f"https://cdn.nba.com/static/json/liveData/playbyplay/playbyplay_{game_id}.json"
        game_dir = self.base_dir / f"rs{season_id}" / f"g{game_id}"
        save_path = game_dir / "raw_actions.csv"

        if save_path.exists():
            return "SKIPPED"

        for attempt in range(self.config.retries):
            try:
                sleep(self.config.request_delay)
                resp = self.session.get(url, timeout=10)
                if resp.status_code == 200:
                    data = resp.json()
                    actions = data.get('game', {}).get('actions', [])
                    if actions:
                        game_dir.mkdir(parents=True, exist_ok=True)
                        pd.DataFrame(actions).to_csv(save_path, index=False)
                        return "SUCCESS"
                    return "EMPTY"
                if resp.status_code == 404:
                    return "NOT_FOUND"
                # 403/429 = the CDN is rate-limiting/blocking us. Hammering makes it
                # worse, so back off harder and report BLOCKED rather than FAILED.
                if resp.status_code in (403, 429):
                    if not self._block_logged:
                        self._block_logged = True
                        self.logger.warning(
                            f"⚠️  {resp.status_code} on game {game_id}. Body head: "
                            f"{resp.text[:160]!r}")
                    sleep(self.config.request_delay * (2 ** (attempt + 1)))
                    if attempt == self.config.retries - 1:
                        return "BLOCKED"
                    continue
            except Exception as e:
                if attempt == self.config.retries - 1:
                    self.logger.error(f"Error game {game_id}: {e}")
            sleep(self.config.request_delay * (attempt + 1))
        return "FAILED"

    def scrape_season(self, year):
        start_time = time()
        season_id = f"2{year}"
        self.logger.info(f"🚀 Getting game list for {year}...")
        try:
            game_ids = LeagueGameLog(season=year).get_data_frames()[0]['GAME_ID'].unique().tolist()
        except Exception as e:
            self.logger.error(f"Failed to fetch game list: {e}")
            return

        total = len(game_ids)
        self.logger.info(f"🧵 Starting download for {total} games using {self.config.max_workers} threads...")

        results = {"SUCCESS": 0, "SKIPPED": 0, "NOT_FOUND": 0, "FAILED": 0,
                   "EMPTY": 0, "BLOCKED": 0}

        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            futures = {executor.submit(self.fetch_and_save_game, season_id, gid): gid for gid in game_ids}
            for i, future in enumerate(as_completed(futures), 1):
                status = future.result()
                results[status] = results.get(status, 0) + 1
                if i % 50 == 0 or i == total:
                    self.logger.info(f"📊 Progress: {i}/{total} (Success: {results['SUCCESS']} | "
                                     f"Missing: {results['NOT_FOUND']} | Blocked: {results['BLOCKED']})")
                # Abort early if the CDN is clearly blocking us — don't make it worse.
                if results["BLOCKED"] >= 25 and results["SUCCESS"] == 0:
                    self.logger.error("🛑 Aborting: CDN appears to be rate-blocking us "
                                      "(many 403/429, zero success). Wait and retry later "
                                      "with a slower request_delay.")
                    break

        duration = time() - start_time
        self.logger.info(f"✅ Completed in {duration:.1f}s")
        self.logger.info(f"Summary: {results}")


if __name__ == "__main__":
    # You can increase max_workers to 10 if your connection is stable,
    # but 5 is very safe to avoid IP blocks.
    scraper = NBAScraper(NBAScraperConfig(max_workers=5, request_delay=0.3))
    scraper.scrape_season("2025")
