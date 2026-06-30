# Changelog

All notable changes to this project are documented here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/); this project predates semantic versioning.

## [Unreleased]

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
