"""FPGM baseline: Filter Pruning via Geometric Median (He et al., CVPR 2019).

Within each DepGraph group, concatenates each channel's flattened conv filter weights
across all member convolutions, computes pairwise Euclidean distances D_ij = ||F_i - F_j||_2,
and scores channel i by sum_j D_ij. Channels with the smallest distance sum lie closest
to the geometric median (most replaceable/redundant) and are pruned first.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.common.depgraph import DepGraphGroupMap, unwrap_detection_model
from src.common.pruning import PruningMask

from .base import mask_from_uniform_scores


def fpgm_scores(model: nn.Module, group_map: DepGraphGroupMap) -> dict[str, np.ndarray]:
    """Compute FPGM distinctiveness scores per group (higher = farther from geometric median = keep)."""
    det = unwrap_detection_model(model)
    name_to_mod = dict(det.named_modules())
    scores: dict[str, np.ndarray] = {}

    for g in group_map.groups:
        blocks: list[torch.Tensor] = []
        for member in g.member_names:
            mod = name_to_mod[member]
            if not isinstance(mod, (nn.Conv2d, nn.Linear)):
                raise TypeError(f"Unsupported module '{member}' of type {type(mod).__name__} in FPGM.")
            blocks.append(mod.weight.detach().float().cpu().flatten(1))
        # Shape: (num_channels, total_filter_dim_across_members)
        feat = torch.cat(blocks, dim=1)
        # Pairwise Euclidean distances; score_i = sum_j ||F_i - F_j||_2
        dists = torch.cdist(feat, feat, p=2)
        scores[g.group_id] = dists.sum(dim=1).numpy().astype(np.float64)
    return scores


def fpgm_mask(
    model: nn.Module,
    group_map: DepGraphGroupMap,
    prune_ratio: float,
    align_to: int = 1,
    min_channels: int = 1,
) -> PruningMask:
    """Build an FPGM pruning mask (pruning the most geometrically redundant channels per group).

    Args:
        model: Prepared dense model (C2f replaced with C2f_v2).
        group_map: DepGraphGroupMap for `model`.
        prune_ratio: Fraction of channels to prune per group (in [0, 1)).
        align_to: Optional channel alignment multiple (e.g., 8 for CPU ONNX Runtime, 1 for unrounded).
        min_channels: Minimum alive channels enforced per group.
    """
    scores = fpgm_scores(model, group_map)
    return mask_from_uniform_scores(
        group_map=group_map,
        scores=scores,
        prune_ratio=prune_ratio,
        align_to=align_to,
        min_channels=min_channels,
        metadata={"baseline": "fpgm"},
    )
