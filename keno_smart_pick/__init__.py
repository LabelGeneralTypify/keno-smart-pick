"""Simulation of keno ticket strategies: smart pick, fixed numbers, hot and cold numbers."""

from .exact import hit_probabilities, hit_probabilities_float
from .simulate import STRATEGIES, simulate

__all__ = ["hit_probabilities", "hit_probabilities_float", "simulate", "STRATEGIES"]
