"""Config must use repo-relative paths only (no machine-specific absolutes)."""

from pathlib import Path

from coachgen import config


def test_paths_are_paths():
    for name in ("PROJECT_ROOT", "DATA_DIR", "RAW_DATA_DIR", "COACH_MAP_PATH",
                 "OUTPUTS_DIR", "SAVED_MODELS_DIR", "SEARCH_DIR"):
        assert isinstance(getattr(config, name), Path)


def test_paths_anchored_under_project_root():
    root = config.PROJECT_ROOT.resolve()
    for p in (config.DATA_DIR, config.RAW_DATA_DIR, config.COACH_MAP_PATH,
              config.OUTPUTS_DIR, config.SAVED_MODELS_DIR, config.SEARCH_DIR):
        assert root in p.resolve().parents or p.resolve() == root


def test_default_run_identity():
    assert config.DEFAULT_RUN_NAME == "subonly_v1"
    assert tuple(config.DEFAULT_PERIODS) == (0, 1, 2, 3)
