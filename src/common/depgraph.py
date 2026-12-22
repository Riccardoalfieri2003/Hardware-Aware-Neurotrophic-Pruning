"""DepGraph group map, YOLO partition tagging, and C2f_v2 compatibility patch.

Provides a deterministic mapping from torch-pruning DepGraph dependency groups to
stable string `group_id` keys, YOLO partition labels ('backbone' | 'neck' | 'head'),
member module names, and downstream consumer names (for pairwise LUT lookups).

Includes the standard C2f -> C2f_v2 replacement required for safe YOLOv8 tracing
in torch-pruning (eliminating the chunk(2, 1) split bottleneck).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import torch
import torch.nn as nn

PartitionName = Literal["backbone", "neck", "head"]

_LAYER_IDX_RE = re.compile(r"^model\.(\d+)(?:\.|$)")


def unwrap_detection_model(model: nn.Module) -> nn.Module:
    """Accept either an Ultralytics YOLO wrapper or a raw torch nn.Module."""
    inner = getattr(model, "model", None)
    if isinstance(inner, nn.Module) and not isinstance(model, nn.Sequential):
        # Ultralytics YOLO.model is DetectionModel; DetectionModel.model is nn.Sequential
        if hasattr(inner, "model") and isinstance(inner.model, nn.Sequential):
            return inner
    return model


def _make_conv_like(template_conv_wrapper: nn.Module, in_c: int, out_c: int) -> nn.Module:
    """Create a Conv wrapper matching Ultralytics Conv(c1, c2, 1, 1) without hard import."""
    cls = type(template_conv_wrapper)
    if cls.__name__ == "Conv" and hasattr(template_conv_wrapper, "conv"):
        return cls(in_c, out_c, 1, 1)
    # Fallback for mock tests using a simple Conv/BN/SiLU container
    has_bias = template_conv_wrapper.conv.bias is not None
    conv = nn.Conv2d(in_c, out_c, kernel_size=1, stride=1, padding=0, bias=has_bias)
    if hasattr(template_conv_wrapper, "bn") and isinstance(template_conv_wrapper.bn, nn.BatchNorm2d):
        bn = nn.BatchNorm2d(
            out_c,
            eps=template_conv_wrapper.bn.eps,
            momentum=template_conv_wrapper.bn.momentum,
            affine=template_conv_wrapper.bn.affine,
            track_running_stats=template_conv_wrapper.bn.track_running_stats,
        )
    else:
        bn = nn.Identity()
    act = getattr(template_conv_wrapper, "act", nn.Identity())

    class _SimpleConvBlock(nn.Module):
        def __init__(self, c: nn.Conv2d, b: nn.Module, a: nn.Module) -> None:
            super().__init__()
            self.conv = c
            self.bn = b
            self.act = a

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.act(self.bn(self.conv(x)))

    return _SimpleConvBlock(conv, bn, act)


def infer_shortcut(bottleneck: nn.Module) -> bool:
    """Infer whether a YOLO Bottleneck block uses a residual addition shortcut."""
    c1 = bottleneck.cv1.conv.in_channels
    c2 = bottleneck.cv2.conv.out_channels
    return bool(c1 == c2 and hasattr(bottleneck, "add") and bottleneck.add)


class C2f_v2(nn.Module):
    """Mathematically equivalent replacement for Ultralytics C2f without chunk(2, 1).

    Replaces cv1 (c1 -> 2*c) + chunk(2, 1) with two independent 1x1 projections:
      cv0 (c1 -> c) and cv1 (c1 -> c)
    so DepGraph can trace and prune both branches independently without split conflicts.
    """

    def __init__(
        self,
        cv0: nn.Module,
        cv1: nn.Module,
        cv2: nn.Module,
        m: nn.ModuleList,
        c: int,
    ) -> None:
        super().__init__()
        self.c = c
        self.cv0 = cv0
        self.cv1 = cv1
        self.cv2 = cv2
        self.m = m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = [self.cv0(x), self.cv1(x)]
        y.extend(block(y[-1]) for block in self.m)
        return self.cv2(torch.cat(y, 1))

    @classmethod
    def from_c2f(cls, c2f: nn.Module) -> "C2f_v2":
        """Build C2f_v2 from an existing Ultralytics C2f module with exact weight transfer."""
        old_cv1 = c2f.cv1
        in_c = old_cv1.conv.in_channels
        total_out = old_cv1.conv.out_channels
        if total_out % 2 != 0:
            raise ValueError(f"C2f cv1 out_channels must be even, got {total_out}.")
        half = total_out // 2

        cv0 = _make_conv_like(old_cv1, in_c, half)
        cv1 = _make_conv_like(old_cv1, in_c, half)

        # Match device & dtype of the original layer
        device = old_cv1.conv.weight.device
        dtype = old_cv1.conv.weight.dtype
        cv0.to(device=device, dtype=dtype)
        cv1.to(device=device, dtype=dtype)

        with torch.no_grad():
            cv0.conv.weight.copy_(old_cv1.conv.weight[:half])
            cv1.conv.weight.copy_(old_cv1.conv.weight[half:])
            if old_cv1.conv.bias is not None:
                cv0.conv.bias.copy_(old_cv1.conv.bias[:half])
                cv1.conv.bias.copy_(old_cv1.conv.bias[half:])

            if (
                hasattr(old_cv1, "bn")
                and isinstance(old_cv1.bn, nn.BatchNorm2d)
                and hasattr(cv0, "bn")
                and isinstance(cv0.bn, nn.BatchNorm2d)
            ):
                for attr in ("weight", "bias", "running_mean", "running_var"):
                    src = getattr(old_cv1.bn, attr, None)
                    if src is not None:
                        getattr(cv0.bn, attr).copy_(src[:half])
                        getattr(cv1.bn, attr).copy_(src[half:])
                if hasattr(old_cv1.bn, "num_batches_tracked") and old_cv1.bn.num_batches_tracked is not None:
                    cv0.bn.num_batches_tracked.copy_(old_cv1.bn.num_batches_tracked)
                    cv1.bn.num_batches_tracked.copy_(old_cv1.bn.num_batches_tracked)

            if hasattr(old_cv1, "act") and hasattr(cv0, "act"):
                cv0.act = old_cv1.act
                cv1.act = old_cv1.act

        # Preserve eval/train mode
        cv0.train(old_cv1.training)
        cv1.train(old_cv1.training)

        return cls(cv0=cv0, cv1=cv1, cv2=c2f.cv2, m=c2f.m, c=half)


def replace_c2f_with_c2f_v2(module: nn.Module) -> int:
    """Recursively replace all Ultralytics C2f modules with C2f_v2 in place.

    Returns the number of C2f modules replaced. Safe to call multiple times (idempotent).
    """
    replaced = 0
    for name, child in list(module.named_children()):
        if type(child).__name__ == "C2f":
            setattr(module, name, C2f_v2.from_c2f(child))
            replaced += 1
        else:
            replaced += replace_c2f_with_c2f_v2(child)
    return replaced


def infer_yolo_partition_boundaries(model: nn.Module) -> tuple[int, int]:
    """Return (backbone_end_exclusive, head_start_inclusive) top-level module indices.

    Uses model.yaml['backbone'] and the Detect head index when available.
    Falls back to standard YOLOv8 indices (backbone: 0..9, neck: 10..21, head: 22+).
    """
    seq = getattr(model, "model", None)
    if isinstance(seq, nn.Sequential):
        n_total = len(seq)
        # Detect head is conventionally the last top-level module
        head_idx = n_total - 1
        for i, m in enumerate(seq):
            if "Detect" in type(m).__name__:
                head_idx = i
                break
        yaml_cfg = getattr(model, "yaml", None)
        if isinstance(yaml_cfg, Mapping) and "backbone" in yaml_cfg:
            n_backbone = len(yaml_cfg["backbone"])
            return n_backbone, head_idx
        if n_total == 23:
            return 10, 22
        # Generic fallback: ~45% backbone, rest neck up to head
        return max(1, head_idx // 2), head_idx
    return 10, 22


def classify_module_partition(
    module_name: str,
    backbone_end: int = 10,
    head_start: int = 22,
) -> PartitionName:
    """Map a dotted module name (e.g., 'model.15.cv2.conv') to backbone / neck / head."""
    match = _LAYER_IDX_RE.match(module_name)
    if match:
        idx = int(match.group(1))
        if idx < backbone_end:
            return "backbone"
        if idx < head_start:
            return "neck"
        return "head"
    lower = module_name.lower()
    if "backbone" in lower:
        return "backbone"
    if "head" in lower or "detect" in lower:
        return "head"
    return "neck"


def find_default_ignored_layers(model: nn.Module) -> list[nn.Module]:
    """Identify output projection layers that must never be pruned (e.g., Detect head).

    Inside Ultralytics Detect heads, the final Conv2d in each cv2/cv3 branch encodes
    4*reg_max box distributions and nc class logits; the dfl conv holds fixed bin weights.
    Intermediate convs inside cv2/cv3 remain prunable ('head' partition).
    """
    ignored: list[nn.Module] = []
    for mod in model.modules():
        cls_name = type(mod).__name__
        if cls_name in {"Detect", "Segment", "Pose", "OBB"}:
            for attr in ("cv2", "cv3"):
                branches = getattr(mod, attr, None)
                if branches is None:
                    continue
                for branch in branches:
                    if isinstance(branch, nn.Sequential) and len(branch) > 0:
                        ignored.append(branch[-1])
            dfl = getattr(mod, "dfl", None)
            if isinstance(dfl, nn.Module):
                ignored.append(dfl)
                for sub in dfl.modules():
                    if isinstance(sub, nn.Conv2d):
                        ignored.append(sub)
        elif isinstance(mod, nn.Conv2d) and mod.groups > 1 and mod.groups != mod.in_channels:
            # Non-depthwise grouped convolutions are skipped by default for safety
            ignored.append(mod)
    # Deduplicate while preserving order
    seen: set[int] = set()
    unique: list[nn.Module] = []
    for m in ignored:
        if id(m) not in seen:
            seen.add(id(m))
            unique.append(m)
    return unique


@dataclass
class GroupInfo:
    """Metadata describing a single coupled DepGraph pruning group."""

    group_id: str
    root_name: str
    root_module_type: str
    num_channels: int
    in_channels: int
    partition: PartitionName
    member_names: list[str] = field(default_factory=list)
    next_layer_names: list[str] = field(default_factory=list)
    is_prunable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GroupInfo":
        return cls(
            group_id=str(data["group_id"]),
            root_name=str(data["root_name"]),
            root_module_type=str(data["root_module_type"]),
            num_channels=int(data["num_channels"]),
            in_channels=int(data.get("in_channels", 0)),
            partition=data["partition"],  # type: ignore[arg-type]
            member_names=[str(x) for x in data.get("member_names", [])],
            next_layer_names=[str(x) for x in data.get("next_layer_names", [])],
            is_prunable=bool(data.get("is_prunable", True)),
        )


@dataclass
class DepGraphGroupMap:
    """Serializable map of all prunable DepGraph groups and their YOLO partitions."""

    groups: list[GroupInfo]
    ignored_layer_names: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.group_by_id: dict[str, GroupInfo] = {g.group_id: g for g in self.groups}
        if len(self.group_by_id) != len(self.groups):
            raise ValueError("Duplicate group_id detected in DepGraphGroupMap.")
        self.partitions: dict[PartitionName, list[str]] = {
            "backbone": [],
            "neck": [],
            "head": [],
        }
        for g in self.groups:
            self.partitions[g.partition].append(g.group_id)

    def __len__(self) -> int:
        return len(self.groups)

    def __iter__(self):
        return iter(self.groups)

    def get(self, group_id: str) -> GroupInfo:
        return self.group_by_id[group_id]

    def summary(self) -> dict[str, Any]:
        return {
            "num_groups": len(self.groups),
            "total_channels": sum(g.num_channels for g in self.groups),
            "by_partition": {p: len(ids) for p, ids in self.partitions.items()},
            "ignored_layers": len(self.ignored_layer_names),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "metadata": dict(self.metadata),
            "ignored_layer_names": list(self.ignored_layer_names),
            "groups": [g.to_dict() for g in self.groups],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DepGraphGroupMap":
        return cls(
            groups=[GroupInfo.from_dict(item) for item in data["groups"]],
            ignored_layer_names=[str(x) for x in data.get("ignored_layer_names", [])],
            metadata=dict(data.get("metadata", {})),
        )


def _module_channels(mod: nn.Module) -> tuple[int, int]:
    """Return (out_channels, in_channels) for Conv2d or Linear."""
    if isinstance(mod, nn.Conv2d):
        return int(mod.out_channels), int(mod.in_channels)
    if isinstance(mod, nn.Linear):
        return int(mod.out_features), int(mod.in_features)
    raise TypeError(f"Unsupported root module type: {type(mod).__name__}")


def _extract_group_members_and_consumers(
    tp_group: Any,
    module_to_name: Mapping[int, str],
) -> tuple[list[str], list[str]]:
    """Separate out-channel members (same feature space) from downstream in-channel consumers."""
    members: list[str] = []
    consumers: list[str] = []
    seen_m: set[str] = set()
    seen_c: set[str] = set()

    for dep, _idxs in tp_group:
        mod = dep.target.module
        name = module_to_name.get(id(mod))
        if name is None:
            continue
        handler_name = getattr(dep.handler, "__name__", "").lower()
        if "in_channel" in handler_name and isinstance(mod, (nn.Conv2d, nn.Linear)):
            if name not in seen_c:
                seen_c.add(name)
                consumers.append(name)
        elif "out_channel" in handler_name and isinstance(mod, (nn.Conv2d, nn.Linear)):
            if name not in seen_m:
                seen_m.add(name)
                members.append(name)
    return members, consumers


def build_depgraph(
    model: nn.Module,
    example_inputs: torch.Tensor,
    ignored_layers: Sequence[nn.Module] | None = None,
    root_module_types: Sequence[type[nn.Module]] = (nn.Conv2d, nn.Linear),
    replace_c2f: bool = True,
    backbone_end: int | None = None,
    head_start: int | None = None,
) -> tuple[DepGraphGroupMap, Any]:
    """Trace `model` with torch-pruning DepGraph and return (DepGraphGroupMap, raw_DG).

    Important:
      - Requires `torch-pruning` installed.
      - Replaces C2f -> C2f_v2 in place when `replace_c2f=True` (recommended for YOLOv8).
      - Enables AutoGrad temporarily during tracing (required by torch-pruning).
    """
    try:
        import torch_pruning as tp
    except ImportError as exc:
        raise ImportError(
            "torch-pruning is required for build_depgraph(). Install with: pip install torch-pruning"
        ) from exc

    det_model = unwrap_detection_model(model)
    n_replaced = replace_c2f_with_c2f_v2(det_model) if replace_c2f else 0

    b_end, h_start = infer_yolo_partition_boundaries(det_model)
    if backbone_end is not None:
        b_end = backbone_end
    if head_start is not None:
        h_start = head_start

    auto_ignored = find_default_ignored_layers(det_model)
    ignored = list(auto_ignored) if ignored_layers is None else list(ignored_layers)

    module_to_name = {id(m): n for n, m in det_model.named_modules()}
    ignored_names = [module_to_name[id(m)] for m in ignored if id(m) in module_to_name]

    # Save requires_grad flags & enable grad during DepGraph tracing
    saved_req_grad = {n: p.requires_grad for n, p in det_model.named_parameters()}
    was_training = det_model.training
    try:
        det_model.eval()
        for p in det_model.parameters():
            p.requires_grad_(True)
        with torch.enable_grad():
            dg = tp.DependencyGraph().build_dependency(det_model, example_inputs=example_inputs)
            raw_groups = list(
                dg.get_all_groups(
                    ignored_layers=ignored,
                    root_module_types=list(root_module_types),
                )
            )
    finally:
        for n, p in det_model.named_parameters():
            if n in saved_req_grad:
                p.requires_grad_(saved_req_grad[n])
        det_model.train(was_training)

    group_infos: list[GroupInfo] = []
    for idx, tp_group in enumerate(raw_groups):
        root_dep, _root_idxs = tp_group[0]
        root_mod = root_dep.target.module
        root_name = module_to_name.get(id(root_mod), f"unknown_{idx}")
        out_ch, in_ch = _module_channels(root_mod)
        members, consumers = _extract_group_members_and_consumers(tp_group, module_to_name)
        if root_name not in members:
            members.insert(0, root_name)
        partition = classify_module_partition(root_name, backbone_end=b_end, head_start=h_start)
        group_id = f"g{idx:03d}_{root_name}"
        group_infos.append(
            GroupInfo(
                group_id=group_id,
                root_name=root_name,
                root_module_type=type(root_mod).__name__,
                num_channels=out_ch,
                in_channels=in_ch,
                partition=partition,
                member_names=members,
                next_layer_names=consumers,
                is_prunable=True,
            )
        )

    group_map = DepGraphGroupMap(
        groups=group_infos,
        ignored_layer_names=ignored_names,
        metadata={
            "model_class": type(det_model).__name__,
            "c2f_replaced": n_replaced,
            "backbone_end": b_end,
            "head_start": h_start,
            "example_input_shape": list(example_inputs.shape),
        },
    )
    return group_map, dg


def save_group_map(group_map: DepGraphGroupMap, path: str | Path) -> Path:
    """Save a DepGraphGroupMap to JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(group_map.to_dict(), f, indent=2)
    return out_path


def load_group_map(path: str | Path) -> DepGraphGroupMap:
    """Load a DepGraphGroupMap from JSON."""
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return DepGraphGroupMap.from_dict(data)
