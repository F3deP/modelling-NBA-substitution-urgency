"""
search.optuna_search — Optuna TPE search over coach-general loss hyperparams (v2).

Trains Q3 ONLY per trial (still the hardest period for TO collapse).
Key points:
  - to_class0_weight fixed at None (excluded from search — it caused always-positive collapse)
  - gamma_to widened to 1.0–5.0 (was tuned wrong in v1 under collapsed TO)
  - to_task_weight range pushed higher: 1.5–4.0 (force more TO gradient)
  - Dataset pre-built ONCE and shared across all trials (avoids re-running _build_cache
    and _compute_distributions on every trial — saves ~5-10s per trial)
  - Scoring: 0.70 * TO_F1 + 0.30 * Sub_F1 (TO matters more now that it can learn)
  - MedianPruner fires after epoch 10 since Q3 converges in ~38 epochs
  - SEARCH_PATIENCE=10, SEARCH_EPOCHS=50

Run:
    python scripts/search.py

The best params are written to ``outputs/search_results/best_params.json``, which the
training entry point auto-loads (see scripts/train.py).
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
MULTI_DATA_DIR  = DATA_DIR
OUTPUT_DIR      = OUTPUTS_DIR
SEARCH_DIR      = _SEARCH_DIR

STUDY_NAME      = "coach_general_loss_v2"  # v1 had to_class0_weight in space — now fixed
PERIOD_IDX      = 2          # Q3 — hardest period for TO collapse
N_TRIALS        = 30         # more trials since each is faster (shared dataset)
SEARCH_EPOCHS   = 50         # Q3 converges in ~38 epochs; 50 gives headroom
SEARCH_PATIENCE = 10         # early-stop patience within each trial

N_STARTUP_TRIALS = 5
PRUNE_AFTER      = 10        # prune earlier (was 15); enough signal by epoch 10

# Fixed during search
HORIZONS         = [3, 12, 24]
HORIZON_WEIGHTS  = [0.2, 0.5, 0.3]
EMB_DIM          = 8
HIDDEN_SIZE      = 64
NUM_LAYERS       = 1
DROPOUT          = 0.0
BATCH_SIZE       = 64
TRAIN_SPLIT      = 0.8
SUB_TASK_WEIGHT  = 1.0

# Q3 always-positive TO precision floor (positive rate at H=12)
# Used to detect collapse in trial scoring.
_Q3_TO_FLOOR    = 0.1030

CPU_THREADS      = 4
torch.set_num_threads(CPU_THREADS)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ─────────────────────────────────────────────────────────────────────────────
# SHARED DATASET  (built once, reused across all trials)
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n[Search] Pre-building Q{PERIOD_IDX+1} dataset (shared across all trials)…")
_name_to_idx, _idx_to_name, _n_coaches = load_coach_index(str(MULTI_DATA_DIR))
_shared_dataset = CoachGeneralDataset(
    str(MULTI_DATA_DIR), PERIOD_IDX,
    horizons=HORIZONS, train_split=TRAIN_SPLIT,
)
print(f"[Search] Dataset ready: {len(_shared_dataset)} sequences | {_n_coaches} coaches\n")


# ─────────────────────────────────────────────────────────────────────────────
# OBJECTIVE
# ─────────────────────────────────────────────────────────────────────────────

def objective(trial: optuna.Trial) -> float:
    # ── Sample hyperparameters ────────────────────────────────────────────────
    # to_class0_weight is FIXED at None (excluded from search).
    # It caused always-positive collapse in v1 when set to 0.02.
    gamma_to        = trial.suggest_float("gamma_to",        1.0, 5.0)
    gamma_sub       = trial.suggest_float("gamma_sub",       1.0, 3.0)
    to_task_weight  = trial.suggest_float("to_task_weight",  1.5, 4.0)
    lr              = trial.suggest_float("lr",              5e-4, 3e-3, log=True)
    label_smoothing = trial.suggest_float("label_smoothing", 0.0,  0.10)

    # ── Pruning callback ──────────────────────────────────────────────────────
    def epoch_callback(epoch: int, to_f1: float) -> None:
        trial.report(to_f1, step=epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    # ── Train Q3 (re-use pre-built dataset, no re-init cost) ─────────────────
    try:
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
            gamma_to        = gamma_to,
            gamma_sub       = gamma_sub,
            to_task_weight  = to_task_weight,
            sub_task_weight = SUB_TASK_WEIGHT,
            to_class0_weight= None,   # fixed — excluded from search space
            label_smoothing = label_smoothing,
            train_split     = TRAIN_SPLIT,
            output_dir      = str(OUTPUT_DIR),
            run_name        = f"search_{trial.number}",
            dataset         = _shared_dataset,    # skip dataset re-init every trial
            epoch_callback  = epoch_callback,
            save_model      = False,
        )
    except optuna.exceptions.TrialPruned:
        raise

    # ── Score ────────────────────────────────────────────────────────────────
    to_f1   = max(history["to_f1"],   default=0.0)
    to_prec = max(history["to_prec"], default=0.0)
    sub_f1  = max(history["sub_f1"],  default=0.0)

    # Guard: sub collapse shouldn't win
    if sub_f1 < 0.20:
        score = to_f1 * 0.1
    else:
        # 70/30 split — TO matters more now that it can actually learn.
        # Collapse runs (prec ≤ floor) still score via to_f1, but real learning
        # (prec > floor) produces higher to_f1 naturally and wins.
        score = 0.70 * to_f1 + 0.30 * sub_f1

    collapsed = "COLLAPSED" if to_prec <= _Q3_TO_FLOOR + 0.005 else "learning"

    print(
        f"\n  Trial {trial.number:>2} | TO {collapsed} | "
        f"TO F1={to_f1:.3f} prec={to_prec:.3f}  Sub F1={sub_f1:.3f}  score={score:.4f}\n"
        f"    gamma_to={gamma_to:.2f}  gamma_sub={gamma_sub:.2f}  "
        f"to_task_w={to_task_weight:.2f}  lr={lr:.5f}  ls={label_smoothing:.3f}",
        flush=True,
    )
    return score


# ─────────────────────────────────────────────────────────────────────────────
# STUDY SETUP
# ─────────────────────────────────────────────────────────────────────────────

def make_study() -> optuna.Study:
    SEARCH_DIR.mkdir(parents=True, exist_ok=True)
    db_path = SEARCH_DIR / f"{STUDY_NAME}.db"
    storage = f"sqlite:///{db_path}"

    sampler = TPESampler(seed=42, n_startup_trials=N_STARTUP_TRIALS)
    pruner  = MedianPruner(
        n_startup_trials = N_STARTUP_TRIALS,
        n_warmup_steps   = PRUNE_AFTER,
        interval_steps   = 1,
    )
    study = optuna.create_study(
        study_name     = STUDY_NAME,
        storage        = storage,
        direction      = "maximize",
        sampler        = sampler,
        pruner         = pruner,
        load_if_exists = True,
    )

    completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    pruned    = len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])
    if completed + pruned > 0:
        print(f"[Search] Resuming study '{STUDY_NAME}': "
              f"{completed} complete, {pruned} pruned → {db_path}")
    else:
        print(f"[Search] New study '{STUDY_NAME}' → {db_path}")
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
        "gamma_to":         raw["gamma_to"],
        "gamma_sub":        raw["gamma_sub"],
        "to_task_weight":   raw["to_task_weight"],
        "lr":               raw["lr"],
        "label_smoothing":  raw["label_smoothing"],
        "to_class0_weight": None,   # always None in v2
        "best_score":       best.value,
    }

    out_path = SEARCH_DIR / "best_params.json"
    with open(out_path, "w") as f:
        json.dump(best_params, f, indent=2)

    print("\n" + "=" * 70)
    print(f"  SEARCH RESULTS ({STUDY_NAME}) — {len(completed)} completed trials")
    print("=" * 70)
    sorted_trials = sorted(completed, key=lambda t: t.value, reverse=True)
    print(f"  {'Rank':>4}  {'Trial':>5}  {'Score':>6}  Params")
    for rank, t in enumerate(sorted_trials[:10], 1):
        p = t.params
        print(f"  {rank:>4}  #{t.number:>4}  {t.value:.4f}  "
              f"γ_TO={p['gamma_to']:.2f}  γ_Sub={p['gamma_sub']:.2f}  "
              f"w_TO={p['to_task_weight']:.2f}  lr={p['lr']:.5f}  "
              f"ls={p['label_smoothing']:.3f}")

    print(f"\n  BEST → trial #{best.number} | score={best.value:.4f}")
    print(f"  Saved → {out_path}")

    print("\n" + "─" * 70)
    print("  Copy this into main.py (coach-general loss section):")
    print("─" * 70)
    print(f"  COACH_GENERAL_GAMMA_TO          = {best_params['gamma_to']:.4f}")
    print(f"  COACH_GENERAL_GAMMA_SUB         = {best_params['gamma_sub']:.4f}")
    print(f"  COACH_GENERAL_TO_TASK_WEIGHT    = {best_params['to_task_weight']:.4f}")
    print(f"  COACH_GENERAL_SUB_TASK_WEIGHT   = {SUB_TASK_WEIGHT}")
    print("  COACH_GENERAL_TO_CLASS0_WEIGHT  = None")
    print(f"  COACH_GENERAL_LR                = {best_params['lr']:.6f}")
    print(f"  COACH_GENERAL_LABEL_SMOOTHING   = {best_params['label_smoothing']:.4f}")
    print("  COACH_GENERAL_RUN_NAME          = \"tofix_v2\"")
    print("  COACH_GENERAL_USE_SEARCH_PARAMS = True  # auto-loads best_params.json")
    print("─" * 70)
    print("  Then run: python main.py  (COACH_GENERAL_TRAIN must be True)")
    print("=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    study = make_study()

    done = len([t for t in study.trials
                if t.state in (optuna.trial.TrialState.COMPLETE,
                               optuna.trial.TrialState.PRUNED)])
    remaining = max(0, N_TRIALS - done)

    if remaining == 0:
        print(f"[Search] Already reached {N_TRIALS} trials. Reporting results.")
        report(study)
        return

    print(
        f"\n[Search] Q3 loss param search v2 | "
        f"{remaining} trials remaining (target={N_TRIALS}) | "
        f"epochs≤{SEARCH_EPOCHS} | patience={SEARCH_PATIENCE} | "
        f"MedianPruner after trial {N_STARTUP_TRIALS} / epoch {PRUNE_AFTER}"
    )

    study.optimize(objective, n_trials=remaining, show_progress_bar=False)
    report(study)


if __name__ == "__main__":
    main()
