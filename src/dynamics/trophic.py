"""Trophic competition between the channels of one layer (or DepGraph group).

Implements the equations of PROPOSAL_dynamics.md. Nothing here knows about YOLO:
the caller measures Taylor importance and activation correlation, calls `step`
every S fine-tuning iterations, and applies the returned mask to the network.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.common.lut import LatencyLUT, compute_tile_costs

MIN_ABUNDANCE = 1e-6


@dataclass(frozen=True)
class TrophicParams:
    """Genes that act on one layer. Defaults are starting points, not tuned values."""

    # Per species (backbone / neck / head)
    lam: float = 1.0  # competition strength
    p: float = 2.0  # niche selectivity: high = only near-duplicates compete
    kappa: float = 0.25  # weight of the metabolic (latency) cost
    theta: float = 0.1  # abundance below which a channel is tagged for removal
    k: int = 5  # consecutive tagged updates before death
    # Global
    beta: float = 0.9  # memory of utility and correlations
    eta0: float = 0.3  # initial step size
    d: float = 0.97  # step size decay per update
    gamma: float = 0.5  # how much of the layer's trophic support is kept (0 = none)

    def __post_init__(self) -> None:
        if not 0 <= self.beta < 1:
            raise ValueError(f"beta must be in [0, 1), got {self.beta}.")
        if not 0 < self.d <= 1:
            raise ValueError(f"d must be in (0, 1], got {self.d}.")
        if self.k < 1:
            raise ValueError(f"k must be at least 1, got {self.k}.")
        if min(self.lam, self.kappa, self.theta, self.gamma) < 0 or min(self.p, self.eta0) <= 0:
            raise ValueError(f"Negative gene, or p / eta0 equal to zero: {self}.")


class TrophicLayer:
    """State and update rule of one ecosystem.

    Args:
        group_id: DepGraph group, used to look up its latency.
        num_channels: Width of the dense layer.
        params: Genes of the species this layer belongs to.
        lut: Latency table (mock or measured).
        support: s_L, the layer's mean importance relative to the other layers.
            Measured once on the dense network, so deaths elsewhere cannot change it.
    """

    def __init__(
        self, group_id: str, num_channels: int, params: TrophicParams, lut: LatencyLUT, support: float = 1.0
    ) -> None:
        if not (np.isfinite(support) and support > 0):
            raise ValueError(f"support must be positive and finite, got {support}.")
        self.group_id = group_id
        self.params = params
        self.lut = lut
        self.support = float(support)
        self.updates = 0
        self.abundance = np.ones(num_channels)
        self.alive = np.ones(num_channels, dtype=bool)
        self._utility = np.zeros(num_channels)
        self._correlation = np.zeros((num_channels, num_channels))
        self._tagged = np.zeros(num_channels, dtype=int)  # consecutive updates below theta

    @property
    def is_empty(self) -> bool:
        """True if every channel died. The genome should then be discarded."""
        return not self.alive.any()

    def step(self, importance: np.ndarray, correlation: np.ndarray) -> np.ndarray:
        """Advance the competition by one update and return a copy of the alive mask.

        Args:
            importance: Taylor importance per channel, shape (n,).
            correlation: Activation correlation, shape (n, n). An undefined (NaN)
                correlation, from a channel that never varies, counts as no overlap.
        Values for dead channels are ignored.
        """
        n = len(self.alive)
        importance = np.asarray(importance, dtype=np.float64)
        correlation = np.asarray(correlation, dtype=np.float64)
        if importance.shape != (n,) or correlation.shape != (n, n):
            raise ValueError(
                f"'{self.group_id}' expects shapes ({n},) and ({n}, {n}), "
                f"got {importance.shape} and {correlation.shape}."
            )
        a = np.flatnonzero(self.alive)
        if a.size == 0:
            return self.alive.copy()
        if not np.isfinite(importance[a]).all() or (importance[a] < 0).any():
            raise ValueError(f"'{self.group_id}': importance of alive channels must be finite and >= 0.")

        g = self.params
        aa = np.ix_(a, a)
        self._utility[a] = g.beta * self._utility[a] + (1 - g.beta) * importance[a]
        self._correlation[aa] = g.beta * self._correlation[aa] + (1 - g.beta) * np.nan_to_num(correlation[aa])

        growth = self._relative_utility(a) - g.kappa * self._cost(a)
        crowding = self._overlap(aa) @ self.abundance[a]
        eta = g.eta0 * g.d**self.updates
        # Exponential (Ricker) form: abundance stays positive for any step size
        self.abundance[a] = np.maximum(self.abundance[a] * np.exp(eta * (growth - crowding)), MIN_ABUNDANCE)
        self.updates += 1

        self._tagged[a] = np.where(self.abundance[a] < g.theta, self._tagged[a] + 1, 0)
        dead = a[self._tagged[a] >= g.k]
        self.alive[dead] = False
        self.abundance[dead] = 0.0
        return self.alive.copy()

    def _relative_utility(self, a: np.ndarray) -> np.ndarray:
        """Utility relative to the alive mean, scaled by the support the layer receives."""
        u = self._utility[a]
        mean = u.mean()
        if mean <= 0:
            return np.zeros_like(u)
        return self.support**self.params.gamma * u / mean

    def _cost(self, a: np.ndarray) -> np.ndarray:
        """Shared tile cost, rescaled to mean 1 so kappa weighs the same at any width."""
        costs = compute_tile_costs(self.lut, self.group_id, self.abundance, self.alive, self.lut.tile_step)
        return costs[a] * a.size

    def _overlap(self, aa: tuple[np.ndarray, ...]) -> np.ndarray:
        """Competition matrix alpha between alive channels."""
        # The moving average starts from zero: undo that bias, or beta would weaken lambda
        rho = self._correlation[aa] / (1 - self.params.beta ** (self.updates + 1))
        alpha = self.params.lam * np.abs(rho) ** self.params.p
        np.fill_diagonal(alpha, 1.0)
        return alpha
