"""
Single source of truth for the project's magic numbers.

Two groups live here so that both the data layer and the core model layer can
import them without creating a circular dependency:

* **Normalization constants** — applied at tensor-build time (DataPreparer) so the
  stored tensors are already scaled, and re-used at read time to invert the scaling
  (e.g. recovering raw timeout/sub counts for event markers in plots).
* **Horizon defaults** — the multi-horizon head configuration shared by the dataset,
  loss, model and cascade.
"""

# ── Normalization constants ──────────────────────────────────────────────────
# Chosen to cover >=99% of real NBA distributions without clipping meaningful
# variation. Stored tensors are scaled by these at build time.
FOUL_MAX     = 20.0   # cumulative team fouls per period (hard cap in game is ~30 total)
TO_MAX       = 6.0    # cumulative local timeouts per period (teams rarely call > 4 in a quarter)
SUBS_MAX     = 15.0   # cumulative local subs per period (extreme upper bound)
CTX_TO_MAX   = 12.0   # pre-period cumulative timeouts (max across full game)
CTX_SUBS_MAX = 30.0   # pre-period cumulative subs (max across full game)
SCORE_MAX    = 160.0  # per-team cumulative game score upper bound (99.9th percentile)

# ── Horizon configuration ────────────────────────────────────────────────────
# Three jointly-trained output heads on one GRU backbone:
#   H=3  (15s)  short  — refines temporal precision (hard gradient)
#   H=12 (60s)  medium — PRIMARY head used for all plots/inference/metrics
#   H=24 (120s) long   — easy gradient, helps the GRU learn event context
DEFAULT_HORIZONS        = [3, 12, 24]
DEFAULT_HORIZON_WEIGHTS = [0.2, 0.5, 0.3]   # short / medium(primary) / long
