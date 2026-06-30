"""
Train the coach-general model (one model per quarter) on the pooled multi-season data.

Loss hyperparameters default to the ``tofix_v2`` search best (auto-loaded from
``outputs/search_results/best_params.json`` when present). After training it draws the
held-out full-game urgency plots and, unless ``--no-cascade``, runs the cascade
tune→evaluate→plot pass.

Examples
--------
    python scripts/train.py                  # train all quarters + plots + cascade
    python scripts/train.py --no-train       # skip training, plot from saved weights
    python scripts/train.py --periods 2      # only Q3
    python scripts/train.py --epochs 50 --no-cascade
"""

import argparse
import json

import _bootstrap  # noqa: F401  (sets up sys.path)
from coachgen.config import DATA_DIR, DEFAULT_PERIODS, DEFAULT_RUN_NAME, OUTPUTS_DIR, SEARCH_DIR
from coachgen.data import load_coach_index
from coachgen.model import (
    plot_coach_general_full_game,
    run_coach_general_cascade,
    train_coach_general_all_periods,
)

# ── Loss configuration (tofix_v2 placeholders; overridden by best_params.json) ──
DEFAULTS = dict(
    gamma_to=2.04, gamma_sub=1.51,
    to_task_weight=1.07, sub_task_weight=1.0,
    to_class0_weight=None, sub_class0_weight=None,
    label_smoothing=0.10, lr=0.00298,
)


def load_best_params(params):
    """Overlay outputs/search_results/best_params.json onto the defaults, if present."""
    path = SEARCH_DIR / "best_params.json"
    if not path.exists():
        print(f"[train] no search params at {path} — using built-in defaults")
        return params
    with open(path) as f:
        bp = json.load(f)
    out = dict(params)
    for k in ("gamma_to", "gamma_sub", "to_task_weight", "lr",
              "label_smoothing", "to_class0_weight"):
        if k in bp:
            out[k] = bp[k]
    print(f"[train] loaded search params from {path}:")
    print(f"    gamma_to={out['gamma_to']:.3f} gamma_sub={out['gamma_sub']:.3f} "
          f"to_task_w={out['to_task_weight']:.3f} lr={out['lr']:.6f} "
          f"ls={out['label_smoothing']:.4f} to_class0={out['to_class0_weight']!r}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--periods", type=int, nargs="+", default=list(DEFAULT_PERIODS),
                    help="quarters to train (0-3). Default: all four.")
    ap.add_argument("--run-name", default=DEFAULT_RUN_NAME, help="weight file tag")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--emb-dim", type=int, default=8)
    ap.add_argument("--hidden-size", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--plot-games", type=int, default=10)
    ap.add_argument("--no-train", action="store_true",
                    help="skip training; (re)draw plots from saved weights only")
    ap.add_argument("--no-cascade", action="store_true", help="skip the cascade pass")
    ap.add_argument("--ignore-search-params", action="store_true",
                    help="use built-in defaults, ignore best_params.json")
    args = ap.parse_args()

    data_folder = str(DATA_DIR)
    output_dir = str(OUTPUTS_DIR)
    periods = tuple(args.periods)

    if not (DATA_DIR / "season_data.pt").exists():
        raise FileNotFoundError(
            f"Pooled multi-season tensor not found in {DATA_DIR}. "
            f"Build it with scripts/prepare_data.py first.")

    _, idx_to_name, n_coaches = load_coach_index(data_folder)
    print(f"[train] {DATA_DIR.name}/ : {n_coaches} coach indices "
          f"(0=UNKNOWN, {n_coaches - 1} distinct) | periods={periods} | run={args.run_name}")

    params = DEFAULTS if args.ignore_search_params else load_best_params(DEFAULTS)

    if not args.no_train:
        train_coach_general_all_periods(
            data_folder=data_folder, periods=periods,
            emb_dim=args.emb_dim, epochs=args.epochs, batch_size=args.batch_size,
            lr=params["lr"], hidden_size=args.hidden_size, patience=args.patience,
            gamma_to=params["gamma_to"], gamma_sub=params["gamma_sub"],
            to_task_weight=params["to_task_weight"], sub_task_weight=params["sub_task_weight"],
            to_class0_weight=params["to_class0_weight"], sub_class0_weight=params["sub_class0_weight"],
            label_smoothing=params["label_smoothing"],
            output_dir=output_dir, run_name=args.run_name,
        )
    else:
        print("[train] --no-train: using saved weights.")

    plot_coach_general_full_game(
        data_folder=data_folder, periods=periods, emb_dim=args.emb_dim,
        hidden_size=args.hidden_size, output_dir=output_dir,
        max_games=args.plot_games, run_name=args.run_name,
    )

    if not args.no_cascade:
        run_coach_general_cascade(
            data_folder=data_folder, periods=periods, emb_dim=args.emb_dim,
            hidden_size=args.hidden_size, output_dir=output_dir,
            tune=True, max_games=args.plot_games, run_name=args.run_name,
        )


if __name__ == "__main__":
    main()
