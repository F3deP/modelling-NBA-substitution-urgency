"""
Optuna TPE search over the coach-general loss hyperparameters (Q3 only per trial).

Writes the best configuration to outputs/search_results/best_params.json, which
scripts/train.py auto-loads. Resumable: re-running continues the same SQLite study.

    python scripts/search.py
"""

import _bootstrap  # noqa: F401
from coachgen.search.optuna_search import main

if __name__ == "__main__":
    main()
