"""Person B: trophic Lotka-Volterra dynamics (see PROPOSAL_dynamics.md)."""

from .signals import LayerSignals, SignalCollector, trophic_support
from .trophic import TrophicLayer, TrophicParams

__all__ = ["LayerSignals", "SignalCollector", "TrophicLayer", "TrophicParams", "trophic_support"]
