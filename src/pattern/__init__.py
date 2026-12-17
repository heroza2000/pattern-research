"""PATTERN -- statistical decision theory for classifying observations into
latent categories, applied to the equity universe shared by the companion
studies in this series.
"""

__version__ = "0.1.0"

from . import classify, cluster, data, simulate, universe, validate

__all__ = ["classify", "cluster", "data", "simulate", "universe", "validate"]
