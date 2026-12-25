"""Measure what the dynamics needs from a network: Taylor importance and correlations.

    with SignalCollector(model, group_map) as collector:
        for batch in batches:
            loss(model, batch).backward()
        signals = collector.pop()          # group_id -> LayerSignals
    support = trophic_support({g: s.importance for g, s in signals.items()})

Choices worth knowing:
  - Activations are read after the activation function: it is what the next layer
    sees, and a masked channel is exactly zero there.
  - Importance is |sum over positions and group members of gradient * activation|,
    computed per image and then averaged, so images cannot cancel each other out.
  - A group with several members (residual connections) is one cell spread over
    several layers: its correlations pool the activations of all of them, each
    centred on its own mean.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from src.common.depgraph import DepGraphGroupMap, unwrap_detection_model


@dataclass(frozen=True)
class LayerSignals:
    """Signals of one group, averaged over the images seen since the last pop()."""

    importance: np.ndarray  # shape (n,)
    correlation: np.ndarray  # shape (n, n); NaN for channels that never vary


class _GroupStats:
    """Running sums for one group."""

    def __init__(self, num_channels: int, members: list[str]) -> None:
        self.n = num_channels
        self.members = members
        self.reset()

    def reset(self) -> None:
        self.images = 0
        self.importance = 0.0
        self.covariance = {}  # member -> (count, sum of a, sum of a a^T)
        self._pending = {}  # members of the current batch -> per-image gradient * activation

    def add(self, member: str, activation: torch.Tensor, gradient: torch.Tensor) -> None:
        a = activation.float()
        self._pending[member] = (a * gradient.float()).flatten(2).sum(2)
        flat = a.transpose(0, 1).flatten(1)
        old = self.covariance.get(member, (0, 0.0, 0.0))
        self.covariance[member] = (
            old[0] + flat.shape[1],
            old[1] + flat.sum(1).double(),
            old[2] + (flat @ flat.T).double(),
        )
        if len(self._pending) == len(self.members):
            per_image = sum(self._pending.values()).abs()
            self.importance = self.importance + per_image.sum(0).double()
            self.images += per_image.shape[0]
            self._pending = {}

    def result(self) -> LayerSignals:
        cov = sum(outer - torch.outer(total, total) / count for count, total, outer in self.covariance.values())
        std = cov.diagonal().clamp(min=0).sqrt()
        std[std <= 1e-6 * std.max()] = float("nan")
        corr = (cov / torch.outer(std, std)).clamp(-1, 1)
        return LayerSignals((self.importance / self.images).cpu().numpy(), corr.cpu().numpy())


class SignalCollector:
    """Hooks a model and accumulates LayerSignals over forward + backward passes.

    Only passes with a backward are counted, so validation runs are ignored. With a
    GradScaler the importance is multiplied by its scale: harmless inside one layer
    as long as the scale does not change between two calls to pop().
    """

    def __init__(self, model: nn.Module, group_map: DepGraphGroupMap) -> None:
        modules = dict(unwrap_detection_model(model).named_modules())
        self._stats: dict[str, _GroupStats] = {}
        self._handles = []
        for g in group_map.groups:
            stats = self._stats[g.group_id] = _GroupStats(g.num_channels, list(g.member_names))
            for name in g.member_names:
                self._handles.append(_output_module(modules, name).register_forward_hook(self._hook(stats, name)))

    @staticmethod
    def _hook(stats: _GroupStats, member: str):
        def on_forward(_module: nn.Module, _inputs, out: torch.Tensor) -> None:
            if out.requires_grad:
                activation = out.detach()
                out.register_hook(lambda gradient: stats.add(member, activation, gradient))

        return on_forward

    def pop(self) -> dict[str, LayerSignals]:
        """Return the signals of every group and start a new accumulation."""
        silent = [gid for gid, s in self._stats.items() if s.images == 0]
        if silent:
            raise RuntimeError(f"No backward pass reached {len(silent)} groups, e.g. {silent[:3]}.")
        signals = {gid: s.result() for gid, s in self._stats.items()}
        for s in self._stats.values():
            s.reset()
        return signals

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "SignalCollector":
        return self

    def __exit__(self, *_exc) -> None:
        self.remove()


def _output_module(modules: Mapping[str, nn.Module], conv_name: str) -> nn.Module:
    """The conv + bn + act block of a convolution, or the convolution if it stands alone."""
    parent, _, leaf = conv_name.rpartition(".")
    if leaf == "conv" and hasattr(modules.get(parent), "act"):
        return modules[parent]
    return modules[conv_name]


def trophic_support(importance: Mapping[str, np.ndarray]) -> dict[str, float]:
    """s_L: mean importance of each layer over the geometric mean of all layers."""
    means = {gid: float(np.mean(v)) for gid, v in importance.items()}
    bad = [gid for gid, m in means.items() if not (np.isfinite(m) and m > 0)]
    if bad:
        raise ValueError(f"Layers without importance cannot be given a support: {bad[:3]}.")
    reference = np.exp(np.mean(np.log(list(means.values()))))
    return {gid: float(m / reference) for gid, m in means.items()}
