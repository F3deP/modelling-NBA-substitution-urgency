# Changelog

All notable changes to this project are documented here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/); this project predates semantic versioning.

## [Unreleased]

### Changed — single-task (substitutions only)
- **Dropped timeout prediction.** The model originally predicted timeouts *and* substitutions;
  timeouts were hard to learn (TO precision ≤0.18) while subs worked well, so the model now
  specialises on substitutions only. Timeout *counts remain as input features* (feats 2 & 8) —
  they help predict subs (coaches often sub during a timeout). No data/tensor change.
- Surface changes: `CoachGeneralGRU` has only `subs_heads`, `forward` → `(sub_logits, h_n)`;
  `MultiHorizonLoss(sub_logits_list, sub_targets, mask)`; metrics expose `sub_*` keys only;
  dataset `__getitem__` → 6-tuple (base) / 7-tuple (coach); cascade + Optuna search optimise
  `F1(Sub)`. New active run tag `subonly_v1` (the dual-task `tofix_v2` weights are a different
  architecture and stay on disk only as a baseline).
- Tests updated to the sub-only signatures; lint + unit suite green.
- **Results — sub-only `subonly_v1` vs dual-task `tofix_v2`** (best primary-head validation
  Sub F1). **Verdict: a statistical tie** — dropping timeouts neither helped nor hurt subs:

  | Quarter | subonly_v1 | tofix_v2 | Δ |
  |---|---|---|---|
  | Q1 | 0.6161 | 0.6238 | −0.008 |
  | Q2 | 0.6306 | 0.6363 | −0.006 |
  | Q3 | 0.6079 | 0.6025 | +0.005 |
  | Q4 | 0.5837 | 0.5788 | +0.005 |
  | mean | 0.6096 | 0.6104 | −0.001 |

  So the model keeps the same substitution performance with a simpler, focused architecture
  (one task, half the heads, no timeout tuning) — and a clean base for sub-specific gains.
  (subonly_v1 trained at batch 128 vs the baseline's 64; the gap is within run-to-run noise.)
- **Cascade** still lifts sub F1 over the primary head on the held-out TEST split:
  Q1 0.599→0.650, Q3 0.588→0.621, Q4 0.567→0.584, Q2 0.624 (tie).

### Known limitations
- `viz/presentation.py` / `scripts/presentation.py` still target the dual-task model and are
  gated off pending a sub-only port.

---

## 0.1.0 — Initial extraction

### Added
- Initial clean extraction of the **Coach-General** model from the original research folder
  (`Reader.1/`) into a packaged `src/coachgen` layout with thin CLI scripts.
- Reusable `core` primitives (dataset, focal/multi-horizon losses, metrics, cascade)
  refactored out of the old `Model2.py` — no legacy model code retained.
- Full data pipeline under `data/` (scraper → reader → preparer → coach attribution → dataset).
- Centralised `config.py` (repo-relative paths) and `constants.py` (normalization maxes +
  horizon defaults) as single sources of truth.
- pytest suite: unit tests on synthetic data (constants, losses, metrics, cascade, dataset
  contract, model, config) plus a `weights`-marked integration test against the shipped
  tensor + trained weights.
- Tooling and policies: ruff lint config, pytest config, `.editorconfig`, pre-commit,
  GitHub Actions CI, `CONTRIBUTING.md`, and `CLAUDE.md`.

### Changed
- Dropped the unused homoscedastic `log_vars` branch from `MultiHorizonLoss` (the
  coach-general model only uses fixed task weights).
- Entry points force UTF-8 stdout/stderr so unicode console output is safe on Windows.

### Fixed
- Undefined `ROOT` reference in the presentation module (surfaced by ruff during the
  extraction; the path was dropped when paths were re-anchored to `config`).
