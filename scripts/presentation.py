"""
(Re)build the CoachGeneral presentation deck under outputs/presentation/CoachGeneral/.

NOTE: the presentation module still targets the OLD dual-task (timeout + substitution)
model and has not yet been ported to the sub-only model. Running it against sub-only
weights will fail. It is intentionally gated off until ported — see CHANGELOG (Unreleased)
and the TODO in src/coachgen/viz/presentation.py.
"""

import sys

import _bootstrap  # noqa: F401


def main():
    print(
        "scripts/presentation.py is disabled on the sub-only model.\n"
        "The deck builder (viz/presentation.py) still assumes the dual-task model and\n"
        "needs porting to substitutions-only before it can run. See CHANGELOG (Unreleased)."
    )
    sys.exit(0)


if __name__ == "__main__":
    main()
