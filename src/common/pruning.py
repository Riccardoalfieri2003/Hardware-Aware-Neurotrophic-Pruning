"""Mask / pruning contract shared across dynamics, baselines, and export.

Convention (STRICT):
    In PruningMask, every entry maps `group_id -> 1D bool numpy array` where:
      - True  = ALIVE (KEEP this channel)
      - False = DEAD  (PRUNE this channel)

Phase 1 (evolution / trophic dynamics) uses ChannelMaskHookManager for fast
soft masking without changing tensor shapes. Phase 2 calls apply_physical_pruning()
to slice real weight matrices via torch-pruning DepGraph.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn

from .depgraph import DepGraphGroupMap, build_depgraph, replace_c2f_with_c2f_v2, unwrap_detection_model


@dataclass
class PruningMask:
    """Validated per-group binary channel mask (True = keep, False = prune)."""

    masks: dict[str, np.ndarray]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized: dict[str, np.ndarray] = {}
        for gid, arr in self.masks.items():
            if isinstance(arr, torch.Tensor):
                arr = arr.detach().cpu().numpy()
            b = np.asarray(arr, dtype=bool)
            if b.ndim != 1:
                raise ValueError(f"Mask for group '{gid}' must be 1D, got shape {b.shape}.")
            normalized[str(gid)] = b.copy()
        self.masks = normalized

    @classmethod
    def all_alive(cls, group_map: DepGraphGroupMap, metadata: dict[str, Any] | None = None) -> "PruningMask":
        """Create an unpruned mask with every channel alive."""
        return cls(
            masks={g.group_id: np.ones(g.num_channels, dtype=bool) for g in group_map.groups},
            metadata=dict(metadata or {}),
        )

    @classmethod
    def from_prune_indices(
        cls,
        group_map: DepGraphGroupMap,
        prune_indices: Mapping[str, list[int]],
        metadata: dict[str, Any] | None = None,
    ) -> "PruningMask":
        """Build a PruningMask from lists of indices to REMOVE per group_id."""
        masks: dict[str, np.ndarray] = {}
        for g in group_map.groups:
            m = np.ones(g.num_channels, dtype=bool)
            idxs = prune_indices.get(g.group_id, [])
            if len(idxs) > 0:
                idx_arr = np.asarray(idxs, dtype=np.int64)
                if np.any(idx_arr < 0) or np.any(idx_arr >= g.num_channels):
                    raise ValueError(
                        f"Prune index out of bounds for '{g.group_id}' (num_channels={g.num_channels})."
                    )
                m[idx_arr] = False
            masks[g.group_id] = m
        return cls(masks=masks, metadata=dict(metadata or {}))

    def validate(
        self,
        group_map: DepGraphGroupMap,
        min_channels: int = 1,
        require_all_groups: bool = True,
    ) -> None:
        """Raise ValueError if mask keys, shapes, or minimum alive counts are invalid."""
        expected_ids = set(group_map.group_by_id.keys())
        actual_ids = set(self.masks.keys())
        unknown = actual_ids - expected_ids
        if unknown:
            raise ValueError(f"Unknown group_ids in PruningMask: {sorted(unknown)[:5]}")
        if require_all_groups:
            missing = expected_ids - actual_ids
            if missing:
                raise ValueError(f"Missing group_ids in PruningMask: {sorted(missing)[:5]}")

        for gid, m in self.masks.items():
            g = group_map.get(gid)
            if m.shape != (g.num_channels,):
                raise ValueError(
                    f"Shape mismatch for group '{gid}': mask has {m.shape}, expected ({g.num_channels},)."
                )
            alive = int(m.sum())
            if alive < min_channels:
                raise ValueError(
                    f"Degenerate mask for group '{gid}': {alive} alive channels < min_channels={min_channels}."
                )

    def is_degenerate(
        self,
        group_map: DepGraphGroupMap,
        min_channels: int = 1,
        min_total_pruned: int = 1,
    ) -> bool:
        """Return True if any layer is emptied (< min_channels) or nothing is pruned."""
        try:
            self.validate(group_map, min_channels=min_channels, require_all_groups=True)
        except ValueError:
            return True
        return self.total_pruned() < min_total_pruned

    def to_prune_indices(self, group_id: str) -> list[int]:
        """Return sorted indices of DEAD channels (mask == False) to remove."""
        return [int(i) for i in np.flatnonzero(~self.masks[group_id])]

    def to_keep_indices(self, group_id: str) -> list[int]:
        """Return sorted indices of ALIVE channels (mask == True) to keep."""
        return [int(i) for i in np.flatnonzero(self.masks[group_id])]

    def alive_counts(self) -> dict[str, int]:
        return {gid: int(m.sum()) for gid, m in self.masks.items()}

    def total_channels(self) -> int:
        return int(sum(m.size for m in self.masks.values()))

    def total_alive(self) -> int:
        return int(sum(int(m.sum()) for m in self.masks.values()))

    def total_pruned(self) -> int:
        return self.total_channels() - self.total_alive()

    def channel_sparsity(self) -> float:
        total = self.total_channels()
        return 0.0 if total == 0 else self.total_pruned() / float(total)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "convention": "True=ALIVE_KEEP, False=DEAD_PRUNE",
            "metadata": dict(self.metadata),
            "masks": {gid: m.astype(int).tolist() for gid, m in sorted(self.masks.items())},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PruningMask":
        masks = {str(gid): np.asarray(vals, dtype=bool) for gid, vals in data["masks"].items()}
        return cls(masks=masks, metadata=dict(data.get("metadata", {})))

    def to_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return out_path

    @classmethod
    def from_json(cls, path: str | Path) -> "PruningMask":
        in_path = Path(path)
        with in_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


class _MaskHook:
    """Forward hook that multiplies a module's output by its group mask.

    A module-level class rather than a closure, so a hooked model can still be
    deep-copied and pickled (Ultralytics does both for EMA and checkpoints).
    """

    def __init__(self, masks: dict[str, torch.Tensor], group_id: str) -> None:
        self.masks = masks
        self.group_id = group_id

    def __deepcopy__(self, memo: dict[int, Any]) -> "_MaskHook":
        # Share the live mask dict so copied models (trainer get_model, EMA) stay in sync.
        return _MaskHook(self.masks, self.group_id)

    def __call__(self, _mod: nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
        m = self.masks[self.group_id]
        if m.device != out.device or m.dtype != out.dtype:
            # Cast locally without mutating the shared mask dict (safe across AMP/FP32 EMA copies).
            m = m.to(device=out.device, dtype=out.dtype)
        shape = [1] * out.ndim
        shape[1] = -1
        return out * m.view(shape)


def _mask_target(name_to_module: Mapping[str, nn.Module], conv_name: str) -> nn.Module:
    """Module whose output must be zeroed to silence the channels of `conv_name`.

    In a conv -> BatchNorm -> activation block, zeroing the conv output is not enough:
    BatchNorm turns the zeros back into non-zero values. Hook the paired BatchNorm.
    """
    conv = name_to_module[conv_name]
    parent_name, _, leaf = conv_name.rpartition(".")
    if leaf == "conv":
        bn = getattr(name_to_module.get(parent_name), "bn", None)
        if isinstance(bn, nn.BatchNorm2d) and bn.num_features == conv.out_channels:
            return bn
    return conv


class ChannelMaskHookManager:
    """Applies soft binary channel masks via non-in-place PyTorch forward hooks.

    Used during Phase 1 trophic dynamics so dead channels output zero without
    reshaping matrices on every update step. The network output is identical to
    that of the physically pruned model. Supports context-manager cleanup.

    `model` must already be prepared (see prepare_model): same module names as the
    group map.
    """

    def __init__(
        self,
        model: nn.Module,
        group_map: DepGraphGroupMap,
        initial_mask: PruningMask | None = None,
    ) -> None:
        self.model = unwrap_detection_model(model)
        self.group_map = group_map
        name_to_module = dict(self.model.named_modules())

        missing = [n for g in group_map.groups for n in g.member_names if n not in name_to_module]
        if missing:
            raise KeyError(
                f"Layers {missing[:3]} from the group map are not in the model. "
                "Did you forget prepare_model()?"
            )

        p0 = next(self.model.parameters())
        self._device = p0.device
        self._dtype = p0.dtype

        self._mask_tensors: dict[str, torch.Tensor] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

        for g in group_map.groups:
            if initial_mask is not None and g.group_id in initial_mask.masks:
                init_arr = initial_mask.masks[g.group_id].astype(np.float32)
            else:
                init_arr = np.ones(g.num_channels, dtype=np.float32)
            self._mask_tensors[g.group_id] = torch.tensor(
                init_arr, device=self._device, dtype=self._dtype
            )
            for member_name in g.member_names:
                target = _mask_target(name_to_module, member_name)
                hook = _MaskHook(self._mask_tensors, g.group_id)
                self._handles.append(target.register_forward_hook(hook))

    def update_mask(self, group_id: str, alive_mask: np.ndarray | torch.Tensor) -> None:
        """Update the live binary mask for one group (True/1 = alive, False/0 = dead)."""
        if group_id not in self._mask_tensors:
            raise KeyError(f"Unknown group_id '{group_id}'.")
        expected = self._mask_tensors[group_id].shape[0]
        if isinstance(alive_mask, torch.Tensor):
            t = alive_mask.detach().to(device=self._device, dtype=self._dtype)
        else:
            t = torch.as_tensor(np.asarray(alive_mask, dtype=np.float32), device=self._device, dtype=self._dtype)
        if t.ndim != 1 or t.shape[0] != expected:
            raise ValueError(f"Mask for '{group_id}' must have shape ({expected},), got {tuple(t.shape)}.")
        self._mask_tensors[group_id].copy_(t)

    def update_all(self, pruning_mask: PruningMask) -> None:
        for gid, arr in pruning_mask.masks.items():
            if gid in self._mask_tensors:
                self.update_mask(gid, arr)

    def export_mask(self, metadata: dict[str, Any] | None = None) -> PruningMask:
        """Export current soft masks as a validated PruningMask snapshot."""
        return PruningMask(
            masks={gid: (t.detach().cpu().numpy() > 0.5) for gid, t in self._mask_tensors.items()},
            metadata=dict(metadata or {}),
        )

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "ChannelMaskHookManager":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove()


def _prune_fn_for_module(tp_module: Any, mod: nn.Module):
    if isinstance(mod, nn.Conv2d):
        return tp_module.prune_conv_out_channels
    if isinstance(mod, nn.Linear):
        return tp_module.prune_linear_out_channels
    raise TypeError(f"No torch-pruning out-channel function for {type(mod).__name__}.")


def apply_physical_pruning(
    model: nn.Module,
    group_map: DepGraphGroupMap,
    pruning_mask: PruningMask,
    example_inputs: torch.Tensor,
    min_channels: int = 1,
    deepcopy_model: bool = True,
    replace_c2f: bool = True,
    verify_forward: bool = True,
) -> nn.Module:
    """Physically remove dead channels from `model` using torch-pruning DepGraph.

    Args:
        model: Dense YOLO DetectionModel (or Ultralytics YOLO wrapper).
        group_map: DepGraphGroupMap generated from the same dense architecture.
        pruning_mask: PruningMask with True = keep, False = prune.
        example_inputs: Dummy tensor matching model input shape (e.g., [1, 3, 640, 640]).
        min_channels: Minimum surviving channels enforced per group (default 1).
        deepcopy_model: If True, returns a pruned clone leaving `model` untouched.
        replace_c2f: Ensure C2f -> C2f_v2 patching before tracing (YOLOv8 compatibility).
        verify_forward: Run a forward pass after pruning to assert zero shape mismatches.

    Returns:
        The physically pruned `nn.Module` (or unwrapped DetectionModel if YOLO passed).
    """
    try:
        import torch_pruning as tp
    except ImportError as exc:
        raise ImportError(
            "torch-pruning is required for apply_physical_pruning(). Install with: pip install torch-pruning"
        ) from exc

    pruning_mask.validate(group_map, min_channels=min_channels, require_all_groups=True)

    target_root = copy.deepcopy(unwrap_detection_model(model)) if deepcopy_model else unwrap_detection_model(model)
    if replace_c2f:
        replace_c2f_with_c2f_v2(target_root)

    # Move dummy input to model device
    try:
        dev = next(target_root.parameters()).device
        ex_in = example_inputs.to(dev)
    except StopIteration:
        ex_in = example_inputs

    # Build a live DependencyGraph on target_root
    _, dg = build_depgraph(
        target_root,
        example_inputs=ex_in,
        replace_c2f=False,
        backbone_end=group_map.metadata.get("backbone_end"),
        head_start=group_map.metadata.get("head_start"),
    )

    name_to_module = dict(target_root.named_modules())
    saved_req_grad = {n: p.requires_grad for n, p in target_root.named_parameters()}
    try:
        for p in target_root.parameters():
            p.requires_grad_(True)
        for g in group_map.groups:
            prune_idxs = pruning_mask.to_prune_indices(g.group_id)
            if not prune_idxs:
                continue
            root_mod = name_to_module.get(g.root_name)
            if root_mod is None:
                raise KeyError(f"Root module '{g.root_name}' for group '{g.group_id}' not found in model.")
            width = getattr(root_mod, "out_channels", getattr(root_mod, "out_features", None))
            if width != g.num_channels:
                raise ValueError(
                    f"'{g.root_name}' has {width} channels but the group map says {g.num_channels}. "
                    "The group map was built on a different model (other size, class count, "
                    "or an already pruned one)."
                )
            prune_fn = _prune_fn_for_module(tp, root_mod)
            tp_group = dg.get_pruning_group(root_mod, prune_fn, idxs=prune_idxs)
            if not dg.check_pruning_group(tp_group):
                raise RuntimeError(
                    f"torch-pruning check_pruning_group failed for '{g.group_id}' (idxs={prune_idxs[:10]})."
                )
            tp_group.prune()
    finally:
        for n, p in target_root.named_parameters():
            if n in saved_req_grad:
                p.requires_grad_(saved_req_grad[n])

    if verify_forward:
        was_training = target_root.training
        target_root.eval()
        with torch.no_grad():
            _ = target_root(ex_in)
        target_root.train(was_training)

    return target_root


def compute_model_stats(model: nn.Module, example_inputs: torch.Tensor) -> dict[str, float | int]:
    """Return params, MACs, and FLOPs (2 * MACs). Uses torch-pruning if installed."""
    det_model = unwrap_detection_model(model)
    try:
        dev = next(det_model.parameters()).device
        ex_in = example_inputs.to(dev)
    except StopIteration:
        ex_in = example_inputs

    try:
        import torch_pruning as tp

        macs, nparams = tp.utils.count_ops_and_params(det_model, ex_in)
        return {
            "params": int(nparams),
            "macs": float(macs),
            "flops": float(2.0 * macs),
        }
    except ImportError:
        nparams = sum(p.numel() for p in det_model.parameters())
        return {
            "params": int(nparams),
            "macs": float("nan"),
            "flops": float("nan"),
        }


def save_pruned_checkpoint(
    model: nn.Module,
    path: str | Path,
    pruning_mask: PruningMask | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a full physically pruned model object (NOT state_dict, since shapes changed)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model": unwrap_detection_model(model),
        "metadata": dict(metadata or {}),
    }
    if pruning_mask is not None:
        payload["pruning_mask"] = pruning_mask.to_dict()
    torch.save(payload, out_path)
    return out_path


def load_pruned_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[nn.Module, PruningMask | None, dict[str, Any]]:
    """Load a full physically pruned model checkpoint (weights_only=False for PyTorch 2.6+)."""
    in_path = Path(path)
    payload = torch.load(in_path, map_location=map_location, weights_only=False)
    if isinstance(payload, dict) and "model" in payload:
        model = payload["model"]
        mask = PruningMask.from_dict(payload["pruning_mask"]) if "pruning_mask" in payload else None
        meta = dict(payload.get("metadata", {}))
        return model, mask, meta
    if isinstance(payload, nn.Module):
        return payload, None, {}
    raise ValueError(f"Unrecognized checkpoint format in {in_path}.")
