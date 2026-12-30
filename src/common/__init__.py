"""Shared interfaces and data contracts for bio-inspired hardware-aware YOLO pruning.

Tracks A (Hardware, Infrastructure & Baselines) and B (Bio-Dynamics & Evolution)
converge exclusively through the modules in this package:
  - lut.py:      Pairwise latency lookup tables (real JSON & mock step) and tile costs.
  - depgraph.py: DepGraph group map, YOLO partition tagging, and C2f_v2 compatibility patch.
  - pruning.py:  PruningMask contract, soft-mask hooks, physical pruning, stats & I/O.
  - trainer.py:  Ultralytics trainer that keeps a pruned architecture (needs ultralytics,
                 so import it explicitly: `from src.common.trainer import ...`).
"""

from .data import (
    VOC_NAMES,
    collect_relative_images,
    ensure_voc_downloaded,
    prepare_voc_splits,
    primary_class_for_image,
    stratified_train_control_split,
    verify_disjoint_splits,
    write_split_lists,
    write_voc_yamls,
)
from .depgraph import (
    C2f_v2,
    DepGraphGroupMap,
    GroupInfo,
    build_depgraph,
    classify_module_partition,
    find_default_ignored_layers,
    infer_shortcut,
    load_group_map,
    prepare_model,
    replace_c2f_with_c2f_v2,
    save_group_map,
    unwrap_detection_model,
)
from .lut import (
    ConvLatencyTable,
    JSONLatencyLUT,
    LatencyLUT,
    MockStepLatencyLUT,
    PairLatencyTable,
    PerConvLatencyLUT,
    compute_tile_costs,
    load_lut,
    save_lut,
)
from .pruning import (
    ChannelMaskHookManager,
    PruningMask,
    apply_physical_pruning,
    compute_model_stats,
    load_pruned_checkpoint,
    save_pruned_checkpoint,
)

__all__ = [
    # lut
    "LatencyLUT",
    "ConvLatencyTable",
    "PerConvLatencyLUT",
    "PairLatencyTable",
    "JSONLatencyLUT",
    "MockStepLatencyLUT",
    "compute_tile_costs",
    "load_lut",
    "save_lut",
    # data
    "VOC_NAMES",
    "collect_relative_images",
    "primary_class_for_image",
    "stratified_train_control_split",
    "verify_disjoint_splits",
    "write_split_lists",
    "write_voc_yamls",
    "ensure_voc_downloaded",
    "prepare_voc_splits",
    # depgraph
    "C2f_v2",
    "GroupInfo",
    "DepGraphGroupMap",
    "build_depgraph",
    "classify_module_partition",
    "prepare_model",
    "find_default_ignored_layers",
    "infer_shortcut",
    "replace_c2f_with_c2f_v2",
    "save_group_map",
    "load_group_map",
    "unwrap_detection_model",
    # pruning
    "PruningMask",
    "ChannelMaskHookManager",
    "apply_physical_pruning",
    "compute_model_stats",
    "save_pruned_checkpoint",
    "load_pruned_checkpoint",
]
