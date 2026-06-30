"""
Run the cascade-inference pass on the saved coach-general weights (no retraining).

For each quarter: load weights → tune (θ_long, θ_med, θ_short) on a held-out TUNE split
→ evaluate primary-head vs cascade on the TEST split → write funnel / lead-time /
retention / θ-search diagnostic plots under outputs/.

    python scripts/cascade.py
    python scripts/cascade.py --no-tune        # use default thresholds (0.30,0.40,0.50)
"""

import argparse

import _bootstrap  # noqa: F401
from coachgen.config import DATA_DIR, DEFAULT_PERIODS, DEFAULT_RUN_NAME, OUTPUTS_DIR
from coachgen.model import run_coach_general_cascade


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--periods", type=int, nargs="+", default=list(DEFAULT_PERIODS))
    ap.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    ap.add_argument("--emb-dim", type=int, default=8)
    ap.add_argument("--hidden-size", type=int, default=64)
    ap.add_argument("--max-games", type=int, default=10)
    ap.add_argument("--no-tune", action="store_true",
                    help="use default thresholds instead of grid-searching per period")
    args = ap.parse_args()

    run_coach_general_cascade(
        data_folder=str(DATA_DIR), periods=tuple(args.periods),
        emb_dim=args.emb_dim, hidden_size=args.hidden_size,
        output_dir=str(OUTPUTS_DIR), tune=not args.no_tune,
        max_games=args.max_games, run_name=args.run_name,
    )


if __name__ == "__main__":
    main()
