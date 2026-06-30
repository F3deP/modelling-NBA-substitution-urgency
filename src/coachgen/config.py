"""
Central path + run configuration for the Coach-General project.

Everything is anchored to ``PROJECT_ROOT`` (the repo folder), so the project is
self-contained and relocatable — no absolute machine paths are hard-coded.

Layout::

    <PROJECT_ROOT>/
      data/
        game_results_multi4/   pooled multi-season tensor + coach side-files (DATA_DIR)
        coach_map.json         curated coach attribution table (COACH_MAP_PATH)
        raw/                   scraper output: rs<season>/g<game_id>/...   (RAW_DATA_DIR)
      outputs/
        saved_models/coach_general/   trained per-period weights + histories
        diagnostics/ validation_plots/ presentation/ search_results/
"""

from pathlib import Path

# Repo root = three levels up from this file (src/coachgen/config.py -> repo).
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ── Data ─────────────────────────────────────────────────────────────────────
DATA_ROOT     = PROJECT_ROOT / "data"
DATA_DIR      = DATA_ROOT / "game_results_multi4"   # pooled tensor consumed by the model
RAW_DATA_DIR  = DATA_ROOT / "raw"                   # scraper writes here; reader/preparer read here
COACH_MAP_PATH = DATA_ROOT / "coach_map.json"       # curated coach map (built on demand if absent)

# ── Outputs ──────────────────────────────────────────────────────────────────
OUTPUTS_DIR   = PROJECT_ROOT / "outputs"
SAVED_MODELS_DIR = OUTPUTS_DIR / "saved_models"
SEARCH_DIR    = OUTPUTS_DIR / "search_results"

# ── Default run identity ─────────────────────────────────────────────────────
# The active (single-task, subs-only) run tag. Weights:
#   outputs/saved_models/coach_general/coach_general_<RUN_NAME>_period_{0-3}.pt
# (The earlier dual-task tofix_v2 weights are a different architecture and are not loadable
#  by the current sub-only model — they remain on disk only as a historical baseline.)
DEFAULT_RUN_NAME = "subonly_v1"
DEFAULT_PERIODS  = (0, 1, 2, 3)   # Q1-Q4
