# Coach-General — modelling NBA substitution urgency

A model of NBA **substitution urgency** from play-by-play data. Each game is encoded as a
fixed-resolution time series (one block every 5 s) and read by a recurrent model that emits,
every 5 s, an **urgency** signal — how ripe the current game state is for the coach to make a
substitution within the next ~60 s. Traced over a whole game, this is a continuous
**urgency curve**.

<p align="center">
  <img src="docs/img/urgency_curve.png" alt="Full-game substitution-urgency curve" width="90%">
</p>

<p align="center"><em>
  Substitution urgency over a full game (5 s resolution). The primary head reads ~60 s ahead;
  the shaded band spans the 15 s and 120 s horizons. Dashed lines mark actual substitutions.
</em></p>

> **This is a fitting model, not a forecaster.** Coach-General *fits* the substitution-urgency
> signal from the observed play-by-play — it says how strongly the current game state calls for
> a sub, and it does that well. It does **not** predict the future course of the game. Turning
> urgency into an actual forward prediction (who gets subbed, when, under a hypothetical score
> run) would require **simulating the game forward** from the current state and reading urgency
> along each simulated path. That simulation layer is deliberately out of scope here and left as
> future work — see [What this is (and isn't)](#what-this-is-and-isnt).

> **Single-task.** The model originally modelled timeouts as well, but timeout urgency proved
> hard to learn while substitutions worked well, so the model now specialises on subs. Timeout
> counts remain as *input features* (they inform sub urgency).

The model is a single GRU backbone trained across all teams/coaches/seasons, with a learned
**per-coach embedding** at the GRU seed: one network for league-wide coaching dynamics,
personalised per coach. A coach who changes team keeps the same embedding, so the model
follows the *coach*, not the team.

This repository is a clean extraction of just the Coach-General model from a larger research
codebase. The trained weights ship with the repo, so you can reproduce every plot below.

## What this is (and isn't)

**What it is — a fitting / descriptive model.** Given the play-by-play up to time *t*,
Coach-General outputs the substitution urgency at *t*. Trained across three seasons it fits
that urgency signal tightly: the traced curve tracks where real substitutions cluster, and the
cascade turns the fitted urgency into an alarm that recovers most actual subs with useful lead
time (see [Results](#results)). In short, it answers *"how sub-ready is this moment?"* and it
answers it well.

**What it isn't — a forward simulator / forecaster.** It does not roll the game forward or
forecast future states; it reads urgency from history that has already happened. It cannot
answer *"if the opponent goes on an 8-0 run over the next two minutes, when does the coach
pull the starters?"* — that is a counterfactual about an unobserved future.

**Future work — prediction via simulation.** A genuine predictor would wrap this urgency model
in a **forward simulation**: sample plausible continuations of the game (score, fouls,
possessions), evaluate urgency along each rollout, and aggregate into a distribution over
*when/whether* a sub happens. The fitted urgency here is exactly the per-step signal such a
Monte-Carlo layer would consume — building that layer is the natural next step.

## Why this is hard

Substitutions are rare per 5-s block (~2.15 % positive), so a naive classifier collapses to
"never sub". Everything in the design exists to beat that imbalance: **focal loss**,
per-horizon **inverse-frequency class weights**, **multi-horizon heads** (15 / 60 / 120 s),
and a coarse→fine **cascade** at inference that combines the three heads into one alarm.

## Results

These numbers measure **how faithfully the fitted urgency tracks real substitutions** on a
held-out test split — not a live forecast. Reading the fitted urgency as an alarm recovers
**93 % of substitutions**, and it rises a **median 120 s ahead** of the actual sub, so the
signal is sharp well before the event rather than coincident with it.

<p align="center">
  <img src="docs/img/lead_time.png" alt="Sub-alarm lead-time distribution" width="70%">
</p>

The cascade lifts substitution F1 over the raw 60 s head on the test split
(Q1 0.599→0.650, Q3 0.588→0.621, Q4 0.567→0.584, Q2 0.624 tie). Dropping the timeout task was
a statistical tie for sub performance — same accuracy, simpler model (see
[`CHANGELOG.md`](CHANGELOG.md) for the full table).

| Quarter | Sub F1 (60 s head) | Sub F1 (cascade) |
|---|---|---|
| Q1 | 0.599 | **0.650** |
| Q2 | 0.624 | 0.624 |
| Q3 | 0.588 | **0.621** |
| Q4 | 0.567 | **0.584** |

<table>
<tr>
<td width="50%"><img src="docs/img/cascade_funnel.png" alt="Cascade retention funnel"></td>
<td width="50%"><img src="docs/img/theta_grid_Q3.png" alt="Cascade threshold grid (Q3)"></td>
</tr>
<tr>
<td align="center"><em>How hard each cascade gate prunes candidate time-steps.</em></td>
<td align="center"><em>F1(Sub) over the full 3-threshold grid; ★ marks the tuned point.</em></td>
</tr>
</table>

## Install

```bash
pip install -e .            # editable install (recommended)
# or
pip install -r requirements.txt
```

Python ≥ 3.10. CPU is fine.

## Quickstart

The trained weights (`outputs/saved_models/coach_general/`, run tag `subonly_v1`) ship with
the repo. The pooled training tensor (`season_data.pt`, 122 MB) does **not** — it exceeds
GitHub's file limit and is fully regenerable, so **build it first** (see
[Rebuilding the data](#rebuilding-the-data), one-time, needs network):

```bash
python scripts/scrape.py 2025      # download play-by-play  -> data/raw/
python scripts/prepare_data.py     # raw -> data/game_results_multi4/season_data.pt
```

With the tensor in place:

```bash
# Redraw full-game urgency plots + run cascade inference from the shipped weights:
python scripts/train.py --no-train

# Retrain all four quarters from scratch (loss params auto-loaded from the search results):
python scripts/train.py

# Cascade inference + diagnostics only:
python scripts/cascade.py
```

Outputs (plots, diagnostics, weights) are written under `outputs/`.

## Rebuilding the data

The pipeline scrapes the NBA CDN and pools multiple seasons into one tensor
`(games, 2 teams, 6 periods, 144 blocks, 10 features)`. The small JSON side-files
(manifest / game metadata / coach index / normalization stats) are tracked so the data spec
is visible without downloading anything.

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
- The primary urgency head is the 60 s horizon; the model also emits 15 s and 120 s
  heads, combined coarse→fine by the cascade at inference.

## License

Released under the [MIT License](LICENSE).
