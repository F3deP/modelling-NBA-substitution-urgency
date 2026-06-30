"""Make ``coachgen`` importable when running scripts without installing the package.

Each script does ``import _bootstrap`` first; this prepends the repo's ``src/`` to
sys.path. If you instead ``pip install -e .`` (see pyproject.toml) this is a no-op.
"""

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# The console prints box-drawing / arrow glyphs (e.g. the "← primary" marker). On a
# Windows default cp1252 console that raises UnicodeEncodeError, so force UTF-8.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
