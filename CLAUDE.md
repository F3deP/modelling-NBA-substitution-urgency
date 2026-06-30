# CLAUDE.md — Coach-General project

Guidance for Claude Code working in this repository. Read this before making changes.

## What this project is

Real-time prediction of NBA **substitutions** — *"will this coach make a substitution in
the next ~60 s?"* — answered every 5 s from play-by-play data, forming an **urgency curve**
over a game.

> **Single-task (subs only).** The model originally predicted timeouts *and* substitutions,
> but timeouts were hard to learn (TO precision ≤0.18) while subs worked well. We dropped the
> timeout *prediction* task to specialise on subs. Timeout *counts stay as input features*
> (feats 2 & 8) — coaches often sub during a timeout, so they help. See CHANGELOG.

The model is **Coach-General**: a single GRU backbone trained across all
teams/coaches/seasons, with a learned **per-coach embedding** injected at the GRU seed.
One backbone learns league-wide coaching dynamics; the embedding personalises per coach
(it follows the coach, not the team — a coach who changes team keeps one embedding id).

The central difficulty is **class imbalance** (per 5-s block: Sub ~2.15% positive). A naive
classifier collapses to "never". Every design choice exists to beat this: focal loss,
per-horizon inverse-frequency class weights, multi-horizon heads, and a coarse→fine cascade
at inference.

This repo was extracted from a larger, disordered research folder to contain **only** the
Coach-General model, cleanly packaged.

## Layout

```
CoachGeneral/
├── CLAUDE.md, README.md, requirements.txt, pyproject.toml
├── scripts/                 thin CLI entry points (argparse); import via _bootstrap
│   ├── scrape.py            NBA CDN  -> data/raw/rs<season>/g<id>/raw_actions.csv
│   ├── prepare_data.py      raw      -> data/game_results_multi4/ (pooled tensor)
│   ├── train.py             train all quarters + full-game plots + cascade
│   ├── cascade.py           cascade inference + diagnostics from saved weights
│   ├── search.py            Optuna loss-hyperparameter search
│   └── presentation.py      (re)build the presentation deck
├── src/coachgen/
│   ├── constants.py         normalization maxes + horizon defaults (single source)
│   ├── config.py            all paths, anchored to PROJECT_ROOT (no machine paths)
│   ├── core/                reusable task primitives (no coach-specific logic)
│   │   ├── dataset.py       CoachHorizonDataset (windowed multi-horizon targets)
│   │   ├── losses.py        FocalCELoss, MultiHorizonLoss
│   │   ├── metrics.py       per-horizon acc/prec/rec/F1
│   │   └── cascade.py       cascade_inference, split_val_tune_test
│   ├── data/                pipeline: scraper → reader → preparer → coaches → dataset
│   │   ├── scraper.py       NBAScraper
│   │   ├── reader.py        Reader (CSV → parquet)
│   │   ├── preparer.py      ModelDataPreparer (parquet → tensor + side-files)
│   │   ├── coaches.py       curated coach attribution table + indexing
│   │   └── dataset.py       CoachGeneralDataset, load_coach_index
│   ├── model/
│   │   ├── coach_general.py CoachGeneralGRU + training + load-only inference plots
│   │   └── cascade_infer.py per-period cascade tune/evaluate/funnel
│   ├── search/optuna_search.py
│   └── viz/presentation.py
├── data/
│   ├── game_results_multi4/ pooled 3-season tensor + coach side-files (shipped)
│   └── coach_map.json       built from coaches.py on demand
└── outputs/
    ├── saved_models/coach_general/  trained per-period weights (run tag tofix_v2)
    └── search_results/best_params.json
```

### Import/dependency direction (keep it acyclic)

`constants` ← `core` ← `data` ← `model` ← `search` / `viz` / `scripts`.
`config` is leaf-level (only paths). Never import `model`/`data` from `core`.

## Data contract (don't break these)

- **Tensor** `(games, 2 teams, 6 periods, 144 blocks, 10 features)`, `float16`. Models
  train on periods 0–3 (Q1–Q4); 144 blocks = 720 s ÷ 5 s.
- **10 stored features** (last dim): `[0] delta_score` (z-normed, train-split stats),
  `[1] this_fouls`, `[2] this_TOs`, `[3] this_subs`, `[4] static-context carrier`
  (blocks 0–3 hold pre-period cumulative this/opp TO/sub; blocks 4+ are 0),
  `[5] score_this`, `[6] score_opp`, `[7] opp_fouls`, `[8] opp_TOs`, `[9] opp_subs`.
  Normalization constants live in `constants.py` — the build path and read path share them.
- **11 GRU inputs** assembled in `CoachHorizonDataset._build_cache`: stored feats
  `[0,1,2,3,5,6,7,8,9]` + `time_in_period` (0→1 over 143 blocks) + `score_momentum`
  (delta_score[t] − delta_score[t−6]). Feat 4 is the static carrier, not a per-block input.
  **Timeout counts (feats 2 & 8) remain inputs** even though TO is no longer a target.
- **Output / target: substitutions only.** The dataset builds sub horizon targets; the model
  has only `subs_heads`. `CoachHorizonDataset.__getitem__` → 6-tuple
  `(x, sc, sub_targets, mask, length, idx)`; `CoachGeneralDataset` → 7-tuple (coach_idx after
  sc). `CoachGeneralGRU.forward` → `(sub_logits, h_n)`.
- **Static context (4-D)** seeds `h_0` via `Linear(4 + emb_dim → 64)` together with the coach embedding.
- **Coach attribution** is **hand-curated** (`data/coaches.py`) at team-season granularity;
  play-by-play has no coach identity and every automated source failed. Mid-season changes
  are flagged in `NEEDS_VERIFY` — treat those labels as noisy. Index 0 = UNKNOWN.

## Conventions

- **Paths:** always go through `coachgen.config`. Do not hard-code absolute paths
  (the original code was full of `C:/Users/.../Reader.1` — that is the thing we removed).
- **Magic numbers:** normalization maxes and horizon defaults belong in `constants.py`.
- **Multi-horizon convention** `horizons=[3,12,24]` → idx0 short (15 s), idx1 medium
  (60 s, **primary** head used for all metrics/plots/inference), idx2 long (120 s).
- **Early stopping** tracks the *real* validation focal loss (`loss_to + loss_sub`), not a
  reweighted total. Keep it that way.
- **Leakage:** class weights + z-norm stats are computed on the **train split only**, and
  splits are **chronological** (manifest sorted by date). Cascade thresholds are tuned on a
  held-out TUNE split, reported on a separate TEST split. Preserve these guarantees.
- Match the surrounding style: section banners (`# ───`), terse comments explaining *why*.

## How to run

```bash
pip install -e .                 # or: pip install -r requirements.txt
python scripts/train.py          # train Q1-Q4 + plots + cascade (data + weights ship with repo)
python scripts/train.py --no-train   # just redraw plots from the shipped weights
python scripts/cascade.py        # cascade inference + diagnostics
python scripts/search.py         # Optuna loss search -> outputs/search_results/best_params.json
python scripts/presentation.py   # rebuild the deck
```

Rebuild data from scratch (needs network for scraping):
```bash
python scripts/scrape.py 2025        # -> data/raw/rs22025/...
python scripts/prepare_data.py       # -> data/game_results_multi4/
```

## Testing & quality gates

```bash
pip install -e ".[dev]"        # pulls pytest + ruff
ruff check .                   # lint (enforced; config in pyproject.toml)
pytest -m "not weights"        # fast unit suite on SYNTHETIC data (seconds)
pytest -m weights              # integration vs the shipped tensor + weights
```

**When you change code, add/adjust a test.** Layout:
- `tests/conftest.py` builds a tiny synthetic pooled folder (`pooled_folder`,
  `pooled_with_events`) so unit tests never touch the 129 MB tensor.
- Tests assert **contracts/invariants** (shapes, the 8-tuple, horizon windowing, metric
  math, cascade gating), not exact float snapshots.
- Anything needing the real artifacts goes behind `@pytest.mark.weights` (auto-skips when
  absent, so CI runs the unit suite without the large files).

The repo is **lint-gated, not auto-formatted**: `ruff check` enforces import order + common
bug classes, but the inherited dense one-liner / aligned style is allowlisted (E701/E702/
E731 etc. in `pyproject.toml`). Do **not** run `ruff format` across the inherited modules —
write new code cleanly within 100 cols. CI (`.github/workflows/ci.yml`) runs lint + unit
tests on 3.10–3.12. See `CONTRIBUTING.md` for the full policy and PR checklist.

## Current state

- Active run tag: **`subonly_v1`** (single-task subs). Weights for Q1–Q4 in
  `outputs/saved_models/coach_general/`. The old dual-task `tofix_v2` weights remain on disk
  as a baseline but are a **different architecture** (they have timeout heads) and are NOT
  loadable by the current model.
- Environment is **CPU-only**; training is feasible (small GRU, ~3690 games × 2).
- Dual-task baseline (tofix_v2) best primary-head **Sub F1**: Q1 0.624, Q2 0.636, Q3 0.603,
  Q4 0.579. The sub-only run is measured against these (see CHANGELOG for results).
- `viz/presentation.py` / `scripts/presentation.py` still target the dual-task model and are
  **gated off** until ported to sub-only (TODO in the module).

## Gotchas

- Tuple arity (sub-only): `CoachHorizonDataset.__getitem__` → **6-tuple**, `CoachGeneralDataset`
  → **7-tuple** (coach_idx after static_context). `CoachGeneralGRU.forward` → **2-tuple**
  `(sub_logits, h_n)`. `MultiHorizonLoss(sub_logits_list, sub_targets, mask)`; metrics use
  `sub_*` keys only.
- `search/optuna_search.py` builds the shared Q3 dataset at **import time** — import it
  only when actually running a search (the script does this), not in light smoke tests.
- The cascade requires exactly **3 horizon heads**.
- On Windows, console plotting/scraping logs use UTF-8; the script `_bootstrap` and the
  search module reconfigure stdout/stderr to utf-8 defensively.
