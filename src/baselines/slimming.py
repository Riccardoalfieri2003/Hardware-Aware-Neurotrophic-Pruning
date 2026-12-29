"""Network Slimming baseline (Liu et al., ICCV 2017).

Scores each DepGraph channel group by the L1 magnitude of its paired BatchNorm
scaling factors |gamma|, aggregated across all member convolutions in the group.
Also provides `bn_l1_regularization_loss` for optional sparsity-regularized
pre-training before pruning.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.common.depgraph import DepGraphGroupMap, unwrap_detection_model
from src.common.pruning import PruningMask

from .base import mask_from_global_scores, mask_from_uniform_scores


def _paired_bn(name_to_mod: dict[str, nn.Module], conv_name: str) -> nn.BatchNorm2d | None:
    """Return the BatchNorm2d paired with `conv_name` in an Ultralytics Conv block, if any."""
    parent_name, _, leaf = conv_name.rpartition(".")
    if leaf == "conv":
        bn = getattr(name_to_mod.get(parent_name), "bn", None)
        if isinstance(bn, nn.BatchNorm2d):
            return bn
    return None


def bn_l1_regularization_loss(model: nn.Module, group_map: DepGraphGroupMap) -> torch.Tensor:
    """Return the sum of |gamma| over all prunable BatchNorm layers (for sparsity training)."""
    det = unwrap_detection_model(model)
    name_to_mod = dict(det.named_modules())
    terms: list[torch.Tensor] = []
    seen: set[int] = set()
    for g in group_map.groups:
        for member in g.member_names:
            bn = _paired_bn(name_to_mod, member)
            if bn is not None and bn.weight is not None and id(bn) not in seen:
                seen.add(id(bn))
                terms.append(bn.weight.abs().sum())
    if not terms:
        p0 = next(det.parameters())
        return torch.zeros((), device=p0.device, dtype=p0.dtype)
    return torch.stack(terms).sum()


def bn_scale_scores(model: nn.Module, group_map: DepGraphGroupMap) -> dict[str, np.ndarray]:
    """Compute per-group Network Slimming scores (mean |gamma| across group members).

    Falls back to mean L1 filter norm for any group member without a paired BatchNorm.
    """
    det = unwrap_detection_model(model)
    name_to_mod = dict(det.named_modules())
    scores: dict[str, np.ndarray] = {}

    for g in group_map.groups:
        member_scores: list[np.ndarray] = []
        for member in g.member_names:
            bn = _paired_bn(name_to_mod, member)
            if bn is not None and bn.weight is not None:
                s = bn.weight.detach().abs().float().cpu().numpy()
            else:
                conv = name_to_mod[member]
                assert isinstance(conv, nn.Conv2d)
                w = conv.weight.detach().float().flatten(1)
                s = w.abs().mean(dim=1).cpu().numpy()
            member_scores.append(s)
        scores[g.group_id] = np.mean(member_scores, axis=0)
    return scores


def network_slimming_mask(
    model: nn.Module,
    group_map: DepGraphGroupMap,
    prune_ratio: float,
    global_ranking: bool = True,
    align_to: int = 1,
    min_channels: int = 1,
) -> PruningMask:
    """Build a Network Slimming pruning mask from BatchNorm |gamma| scores.

    Args:
        model: Prepared dense model (C2f replaced with C2f_v2).
        group_map: DepGraphGroupMap for `model`.
        prune_ratio: Target fraction of channels to prune (in [0, 1)).
        global_ranking: If True (classic Network Slimming), threshold globally across all
            groups; if False, prune `prune_ratio` uniformly per group.
        align_to: Optional channel alignment multiple (e.g., 8 for CPU ONNX Runtime, 1 for unrounded).
        min_channels: Minimum alive channels enforced per group.
    """
    scores = bn_scale_scores(model, group_map)
    fn = mask_from_global_scores if global_ranking else mask_from_uniform_scores
    return fn(
        group_map=group_map,
        scores=scores,
        prune_ratio=prune_ratio,
        align_to=align_to,
        min_channels=min_channels,
        metadata={"baseline": "network_slimming"},
    )
