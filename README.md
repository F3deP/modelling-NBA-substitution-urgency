# Coach-General — predicting NBA substitutions

Real-time prediction of NBA **substitutions** from play-by-play data. Each game is encoded as
a fixed-resolution time series (one block every 5 s) and read by a recurrent model that emits,
every 5 s, the probability that the coach makes a substitution within the next ~60 s — an
**urgency curve** over the game.

> **Single-task.** The model originally predicted timeouts as well, but timeouts proved hard
> to learn while substitutions worked well, so the model now specialises on subs. Timeout
> counts remain as *input features* (they help predict subs).

The model is a single GRU backbone trained across all teams/coaches/seasons, with a learned
**per-coach embedding** at the GRU seed: one network for league-wide coaching dynamics,
personalised per coach. A coach who changes team keeps the same embedding, so the model
follows the *coach*, not the team.

This repository is a clean extraction of just the Coach-General model from a larger research
codebase. It ships with the pooled 3-season tensor and the trained weights, so you can run
inference and plots immediately.

## Install

```bash
pip install -e .            # editable install (recommended)
# or
pip install -r requirements.txt
```

Python ≥ 3.10. CPU is fine.

## Quickstart

The pooled data (`data/game_results_multi4/`) and trained weights
(`outputs/saved_models/coach_general/`, run tag `tofix_v2`) are included.

```bash
# Redraw full-game urgency plots + run cascade inference from the shipped weights:
python scripts/train.py --no-train

# Retrain all four quarters from scratch (loss params auto-loaded from the search results):
python scripts/train.py

# Cascade inference + diagnostics only:
python scripts/cascade.py

# Rebuild the presentation deck under outputs/presentation/CoachGeneral/:
python scripts/presentation.py
```

Outputs (plots, diagnostics, weights) are written under `outputs/`.

## Rebuilding the data from scratch

Only needed to add a season or regenerate tensors (scraping needs network access):

```bash
python scripts/scrape.py 2025      # download 2025-26 play-by-play -> data/raw/
python scripts/prepare_data.py     # raw -> data/game_results_multi4/ (pooled tensor)
```

## Hyperparameter search

```bash
python scripts/search.py           # Optuna TPE over the loss config (Q3); resumable
```

Best params are written to `outputs/search_results/best_params.json` and auto-loaded by
`scripts/train.py`.

## Project structure

See [`CLAUDE.md`](CLAUDE.md) for the full architecture, data contract, and conventions.
In brief:

- `src/coachgen/data` — pipeline: scrape → read → prepare → coach attribution → dataset
- `src/coachgen/core` — reusable primitives: dataset, losses, metrics, cascade
- `src/coachgen/model` — the coach-general GRU, training, inference, cascade driver
- `src/coachgen/search` — Optuna loss search
- `src/coachgen/viz` — presentation / figures
- `scripts/` — CLI entry points

## Development

```bash
pip install -e ".[dev]"        # package + pytest + ruff + pre-commit
ruff check .                   # lint
pytest -m "not weights"        # fast unit suite (synthetic data)
pytest -m weights              # integration test vs the shipped weights
```

Standards, testing policy, and the PR checklist live in [`CONTRIBUTING.md`](CONTRIBUTING.md);
CI runs lint + the unit suite on every push. Changes are recorded in
[`CHANGELOG.md`](CHANGELOG.md).

## Notes

- Coach identities are **hand-curated** (`src/coachgen/data/coaches.py`) at team-season
  granularity; play-by-play carries no coach data. Mid-season changes are flagged for
  verification and should be treated as noisy labels.
- The primary prediction head is the 60 s horizon; the model also emits 15 s and 120 s
  heads, combined coarse→fine by the cascade at inference.
