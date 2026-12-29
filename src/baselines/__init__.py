"""Engineering pruning baselines (Phase 2, Person A).

All baselines produce validated `PruningMask` objects compatible with
`ChannelMaskHookManager`, `apply_physical_pruning`, and the shared Phase 2
fine-tuning pipeline. Every baseline supports `align_to` (e.g. `align_to=8`
for CPU ONNX Runtime multiples of 8, or `align_to=1` for unrounded comparisons).
"""

from .base import mask_from_global_scores, mask_from_uniform_scores, round_channel_count
from .dense import dense_baseline_mask
from .fpgm import fpgm_mask, fpgm_scores
from .slimming import bn_l1_regularization_loss, bn_scale_scores, network_slimming_mask
from .taylor import uniform_taylor_mask

__all__ = [
    "round_channel_count",
    "mask_from_uniform_scores",
    "mask_from_global_scores",
    "dense_baseline_mask",
    "uniform_taylor_mask",
    "bn_scale_scores",
    "bn_l1_regularization_loss",
    "network_slimming_mask",
    "fpgm_scores",
    "fpgm_mask",
]
