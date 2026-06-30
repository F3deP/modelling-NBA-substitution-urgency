"""
coachgen — NBA Coach-General model.

A single GRU backbone trained across all teams/coaches/seasons, with a learned
per-coach embedding injected at the GRU seed. One backbone learns league-wide
coaching dynamics; the embedding personalises per coach. Predicts, every 5 s, the
probability that a coach calls a timeout / makes a substitution within the next ~60 s.

Subpackages
-----------
- ``coachgen.data``   data pipeline: scraper → reader → preparer → coaches → dataset
- ``coachgen.core``   reusable task primitives: dataset, losses, metrics, cascade
- ``coachgen.model``  the coach-general GRU, training, inference, cascade driver
- ``coachgen.search`` Optuna hyperparameter search over the loss configuration
- ``coachgen.viz``    presentation / figure generation
"""

from . import config, constants

__all__ = ["config", "constants"]
