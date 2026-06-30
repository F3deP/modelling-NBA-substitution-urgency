"""
search.optuna_search — Optuna TPE search over the substitution-model loss hyperparameters.

Trains Q3 only per trial (one representative quarter), maximising primary-head Sub F1.
Search space: gamma_sub (focal), lr, label_smoothing. The dataset is built ONCE and shared
across all trials.

Run:
    python scripts/search.py

The best params are written to ``outputs/search_results/best_params.json``, which
scripts/train.py auto-loads.
"""

import json
import sys

import optuna
import torch
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from ..config import DATA_DIR, OUTPUTS_DIR
from ..config import SEARCH_DIR as _SEARCH_DIR
from ..data import CoachGeneralDataset, load_coach_index
from ..model import train_coach_general

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
MULTI_DATA_DIR = DATA_DIR
OUTPUT_DIR     = OUTPUTS_DIR
SEARCH_DIR     = _SEARCH_DIR

STUDY_NAME      = "sub_only_v1"
PERIOD_IDX      = 2          # Q3 — representative quarter
N_TRIALS        = 30
SEARCH_EPOCHS   = 50
SEARCH_PATIENCE = 10

N_STARTUP_TRIALS = 5
PRUNE_AFTER      = 10

# Fixed during search
HORIZONS         = [3, 12, 24]
HORIZON_WEIGHTS  = [0.2, 0.5, 0.3]
EMB_DIM          = 8
HIDDEN_SIZE      = 64
NUM_LAYERS       = 1
DROPOUT          = 0.0
BATCH_SIZE       = 64
TRAIN_SPLIT      = 0.8

CPU_THREADS      = 4
torch.set_num_threads(CPU_THREADS)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ─────────────────────────────────────────────────────────────────────────────
# SHARED DATASET  (built once, reused across all trials)
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n[Search] Pre-building Q{PERIOD_IDX+1} dataset (shared across all trials)…")
_name_to_idx, _idx_to_name, _n_coaches = load_coach_index(str(MULTI_DATA_DIR))
_shared_dataset = CoachGeneralDataset(
    str(MULTI_DATA_DIR), PERIOD_IDX, horizons=HORIZONS, train_split=TRAIN_SPLIT,
)
print(f"[Search] Dataset ready: {len(_shared_dataset)} sequences | {_n_coaches} coaches\n")


# ─────────────────────────────────────────────────────────────────────────────
# OBJECTIVE
# ─────────────────────────────────────────────────────────────────────────────

def objective(trial: optuna.Trial) -> float:
    gamma_sub       = trial.suggest_float("gamma_sub",       1.0, 3.0)
    lr              = trial.suggest_float("lr",              5e-4, 3e-3, log=True)
    label_smoothing = trial.suggest_float("label_smoothing", 0.0,  0.10)

    def epoch_callback(epoch: int, sub_f1: float) -> None:
        trial.report(sub_f1, step=epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    _, _, _, _, history, _ = train_coach_general(
        data_folder     = str(MULTI_DATA_DIR),
        period_idx      = PERIOD_IDX,
        horizons        = HORIZONS,
        horizon_weights = HORIZON_WEIGHTS,
        emb_dim         = EMB_DIM,
        epochs          = SEARCH_EPOCHS,
        batch_size      = BATCH_SIZE,
        lr              = lr,
        hidden_size     = HIDDEN_SIZE,
        num_layers      = NUM_LAYERS,
        dropout         = DROPOUT,
        patience        = SEARCH_PATIENCE,
        gamma_sub       = gamma_sub,
        label_smoothing = label_smoothing,
        train_split     = TRAIN_SPLIT,
        output_dir      = str(OUTPUT_DIR),
        run_name        = f"search_{trial.number}",
        dataset         = _shared_dataset,
        epoch_callback  = epoch_callback,
        save_model      = False,
    )

    sub_f1 = max(history["sub_f1"], default=0.0)
    print(f"\n  Trial {trial.number:>2} | Sub F1={sub_f1:.3f} | "
          f"gamma_sub={gamma_sub:.2f} lr={lr:.5f} ls={label_smoothing:.3f}", flush=True)
    return sub_f1


# ─────────────────────────────────────────────────────────────────────────────
# STUDY SETUP
# ─────────────────────────────────────────────────────────────────────────────

def make_study() -> optuna.Study:
    SEARCH_DIR.mkdir(parents=True, exist_ok=True)
    db_path = SEARCH_DIR / f"{STUDY_NAME}.db"
    storage = f"sqlite:///{db_path}"

    sampler = TPESampler(seed=42, n_startup_trials=N_STARTUP_TRIALS)
    pruner  = MedianPruner(n_startup_trials=N_STARTUP_TRIALS,
                           n_warmup_steps=PRUNE_AFTER, interval_steps=1)
    study = optuna.create_study(
        study_name=STUDY_NAME, storage=storage, direction="maximize",
        sampler=sampler, pruner=pruner, load_if_exists=True,
    )
    completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    pruned    = len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])
    if completed + pruned > 0:
        print(f"[Search] Resuming study '{STUDY_NAME}': {completed} complete, {pruned} pruned")
    else:
        print(f"[Search] New study '{STUDY_NAME}' -> {db_path}")
    return study


# ─────────────────────────────────────────────────────────────────────────────
# RESULTS REPORTING
# ─────────────────────────────────────────────────────────────────────────────

def report(study: optuna.Study) -> None:
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        print("\n[Search] No completed trials — nothing to report.")
        return

    best = study.best_trial
    raw  = best.params.copy()
    best_params = {
        "gamma_sub":       raw["gamma_sub"],
        "lr":              raw["lr"],
        "label_smoothing": raw["label_smoothing"],
        "best_score":      best.value,
    }
    out_path = SEARCH_DIR / "best_params.json"
    with open(out_path, "w") as f:
        json.dump(best_params, f, indent=2)

    print("\n" + "=" * 70)
    print(f"  SEARCH RESULTS ({STUDY_NAME}) — {len(completed)} completed trials")
    print("=" * 70)
    for rank, t in enumerate(sorted(completed, key=lambda t: t.value, reverse=True)[:10], 1):
        p = t.params
        print(f"  {rank:>4}  #{t.number:>4}  Sub F1={t.value:.4f}  "
              f"γ_Sub={p['gamma_sub']:.2f}  lr={p['lr']:.5f}  ls={p['label_smoothing']:.3f}")
    print(f"\n  BEST -> trial #{best.number} | Sub F1={best.value:.4f}")
    print(f"  Saved -> {out_path}")
    print("  Then run: python scripts/train.py")
    print("=" * 70)


def main() -> None:
    study = make_study()
    done = len([t for t in study.trials
                if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)])
    remaining = max(0, N_TRIALS - done)
    if remaining == 0:
        print(f"[Search] Already reached {N_TRIALS} trials. Reporting results.")
        report(study)
        return
    print(f"\n[Search] Sub-only loss search | {remaining} trials remaining (target={N_TRIALS}) | "
          f"epochs<={SEARCH_EPOCHS} patience={SEARCH_PATIENCE}")
    study.optimize(objective, n_trials=remaining, show_progress_bar=False)
    report(study)


if __name__ == "__main__":
    main()
