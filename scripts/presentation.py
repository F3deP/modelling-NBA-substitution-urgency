"""
(Re)build the CoachGeneral presentation deck under outputs/presentation/CoachGeneral/.

Generates the data / model / training / results figures from the saved weights and the
pooled tensor. Requires the trained weights for the active run name to exist.

    python scripts/presentation.py
"""

import _bootstrap  # noqa: F401
from coachgen.viz.presentation import main

if __name__ == "__main__":
    main()
