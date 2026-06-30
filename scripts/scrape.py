"""
Scrape one NBA season's play-by-play into data/raw/rs<season>/g<game_id>/raw_actions.csv.

Season is the start year as a string, e.g. "2025" for the 2025-26 season. Be gentle —
the CDN rate-limits; keep request_delay >= 0.3 and max_workers <= 5.

    python scripts/scrape.py 2025
    python scripts/scrape.py 2025 --max-workers 5 --request-delay 0.3
"""

import argparse

import _bootstrap  # noqa: F401
from coachgen.data.scraper import NBAScraper, NBAScraperConfig


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("season", help='season start year, e.g. "2025" for 2025-26')
    ap.add_argument("--max-workers", type=int, default=5)
    ap.add_argument("--request-delay", type=float, default=0.3)
    args = ap.parse_args()

    scraper = NBAScraper(NBAScraperConfig(
        max_workers=args.max_workers, request_delay=args.request_delay))
    scraper.scrape_season(args.season)


if __name__ == "__main__":
    main()
