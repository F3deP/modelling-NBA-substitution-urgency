# Contributing

Engineering standards for the Coach-General repo. The goal is a small, clean, well-tested
codebase — keep it that way.

## Setup

```bash
python -m venv .venv && . .venv/Scripts/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"        # package + dev tools (pytest, ruff, pre-commit)
pre-commit install             # run lint/format on every commit (optional but recommended)
```

## Quality gates (must pass before any commit)

```bash
ruff check .                   # lint (enforced)
pytest -m "not weights"        # fast unit suite (no large artifacts needed)
pytest -m weights              # integration vs shipped tensor + weights (when present)
```

`ruff check` and the unit suite are the enforced gates; CI runs them on every push/PR
(see `.github/workflows/ci.yml`). Green CI is required to merge.

> The repo is **lint-gated, not auto-formatted**: the inherited plotting/training code uses
> a deliberate aligned + dense one-liner style (allowlisted in `pyproject.toml`). Don't run
> `ruff format` across it — write new code cleanly within the 100-col limit and let the
> linter catch real issues.

## Testing policy

- **Every behaviour change ships with a test.** New public function → a unit test; bug fix
  → a regression test that fails before and passes after.
- Unit tests must **not** depend on the shipped 129 MB tensor or trained weights — build a
  tiny synthetic pooled folder via the `conftest` helpers (`pooled_folder`,
  `pooled_with_events`). Tests should run in seconds.
- Tests that genuinely need the real artifacts go behind the `@pytest.mark.weights` marker
  so they auto-skip in a clean checkout.
- Prefer testing **invariants and contracts** (tensor shapes, the 8-tuple arity, horizon
  windowing, metric math, cascade gating) over snapshotting exact float outputs.

## Architectural rules (do not break)

1. **Dependency direction is acyclic:**
   `constants` ← `core` ← `data` ← `model` ← `search`/`viz`/`scripts`.
   `config` is leaf-level (paths only). Never import `data`/`model` from `core`.
2. **No hard-coded paths.** Everything goes through `coachgen.config` (anchored to the repo
   root). Removing the original `C:/.../Reader.1` absolutes is the whole point of this repo.
3. **Magic numbers live in `coachgen.constants`** (normalization maxes, horizon defaults).
4. **Respect the data contract** documented in `CLAUDE.md` (10 stored features, 11 GRU
   inputs, the static-context carrier, chronological splits, train-only stats). Changing it
   invalidates the shipped tensor and weights.
5. **Don't reintroduce the old monolith.** This repo is Coach-General only; no Model1/Model2.

## Style

- Match the surrounding code: section banners (`# ───`), comments that explain *why* not
  *what*. Line length 100; ruff enforces import order and common bug classes.
- The ported plotting code uses a deliberately dense one-liner style (`a; b`,
  `if x: return`). That style is allowlisted in `pyproject.toml` for the inherited modules —
  do not "fix" it wholesale, but write new code cleanly.
- Public modules/functions get a docstring stating intent and, where relevant, shapes.

## Commits & branches

- Work on a feature branch; open a PR into the default branch.
- Conventional-style messages: `feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `chore:`.
- Keep PRs focused; update `CHANGELOG.md` under *Unreleased* for user-visible changes.

## PR checklist

- [ ] `ruff check .` clean
- [ ] `pytest -m "not weights"` green; new/changed behaviour has tests
- [ ] No hard-coded paths; new constants in `constants.py`
- [ ] Docstrings on new public APIs; `CHANGELOG.md` updated if user-visible
- [ ] Data contract preserved (or shipped tensor/weights regenerated and the change explained)
