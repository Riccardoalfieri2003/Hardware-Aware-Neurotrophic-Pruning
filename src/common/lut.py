"""Latency Lookup Table (LUT) contracts and shared tile-cost calculation.

Supports:
  1. MockStepLatencyLUT: Idealized step-function LUT (default tile step = 16) so
     Track B can build and test trophic dynamics before real hardware profiling finishes.
  2. PerConvLatencyLUT: Measured per-convolution latency tables `(conv_name, in_ch, out_ch) -> ms`
     (agreed in Proposal v2 / Gate 1). Eliminates double-counting in full-network latency
     and preserves misaligned-width penalties on CPU runtimes (e.g. ONNX Runtime).
  3. JSONLatencyLUT: Legacy pairwise-layer latency LUT kept for backwards compatibility.
  4. compute_tile_costs: Shared tile-based metabolic cost m_i (Section 10, Fig. 14),
     evaluated at actual partial-tile widths so linear curves incur no artificial step bias.

All latencies are expressed in milliseconds (ms).
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


def _to_numpy_1d(arr: Any, dtype: Any) -> np.ndarray:
    """Convert a numpy array, torch tensor, or sequence to a 1D numpy array."""
    if _HAS_TORCH and isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    out = np.asarray(arr, dtype=dtype)
    if out.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {out.shape}")
    return out


@dataclass
class PairLatencyTable:
    """Measured latency grid for a single layer pair (layer l out, layer l+1 in).

    Two storage modes are supported:
      - Coupled 1D mode: len(in_channels) == 0, latency_ms has shape [len(out_channels)].
        Represents the combined pair cost when out_ch == next_in_ch.
      - Decoupled 2D mode: latency_ms has shape [len(out_channels), len(in_channels)].
    """

    out_channels: list[int]
    latency_ms: list[Any]
    in_channels: list[int] | None = None
    base_overhead_ms: float = 0.0

    def __post_init__(self) -> None:
        if len(self.out_channels) == 0:
            raise ValueError("out_channels must be non-empty.")
        if any(self.out_channels[i] >= self.out_channels[i + 1] for i in range(len(self.out_channels) - 1)):
            raise ValueError("out_channels must be strictly ascending.")

        arr = np.asarray(self.latency_ms, dtype=np.float64)
        if self.in_channels is None:
            if arr.ndim != 1 or arr.shape[0] != len(self.out_channels):
                raise ValueError(
                    f"1D latency_ms shape {arr.shape} must match len(out_channels)={len(self.out_channels)}."
                )
        else:
            if len(self.in_channels) == 0:
                raise ValueError("in_channels, when provided, must be non-empty.")
            if any(self.in_channels[i] >= self.in_channels[i + 1] for i in range(len(self.in_channels) - 1)):
                raise ValueError("in_channels must be strictly ascending.")
            expected = (len(self.out_channels), len(self.in_channels))
            if arr.ndim != 2 or arr.shape != expected:
                raise ValueError(f"2D latency_ms shape {arr.shape} must match {expected}.")
        self._arr = arr
        self._out = np.asarray(self.out_channels, dtype=np.float64)
        self._in = np.asarray(self.in_channels, dtype=np.float64) if self.in_channels is not None else None

    @staticmethod
    def _lookup_1d_ceil_or_interp(xs: np.ndarray, ys: np.ndarray, x: int, mode: str) -> float:
        if x <= 0:
            return 0.0
        if mode == "ceil":
            idx = int(np.searchsorted(xs, x, side="left"))
            idx = min(idx, len(xs) - 1)
            return float(ys[idx])
        if mode == "nearest":
            idx = int(np.argmin(np.abs(xs - x)))
            return float(ys[idx])
        if mode == "linear":
            return float(np.interp(float(x), xs, ys))
        raise ValueError(f"Unknown lookup mode '{mode}'. Use 'ceil', 'nearest', or 'linear'.")

    def query(self, out_ch: int, next_in_ch: int, mode: str = "ceil") -> float:
        """Query pairwise latency (ms) for (out_ch, next_in_ch)."""
        if out_ch <= 0 or next_in_ch <= 0:
            return 0.0
        if self._in is None:
            # Coupled 1D grid: fall back to out_ch (or max if caller passed mismatched dims)
            return self._lookup_1d_ceil_or_interp(self._out, self._arr, out_ch, mode)
        if mode == "ceil":
            oi = min(int(np.searchsorted(self._out, out_ch, side="left")), len(self._out) - 1)
            ii = min(int(np.searchsorted(self._in, next_in_ch, side="left")), len(self._in) - 1)
            return float(self._arr[oi, ii])
        if mode == "nearest":
            oi = int(np.argmin(np.abs(self._out - out_ch)))
            ii = int(np.argmin(np.abs(self._in - next_in_ch)))
            return float(self._arr[oi, ii])
        if mode == "linear":
            # Bilinear interpolation over clamped grid coordinates
            oc = float(np.clip(out_ch, self._out[0], self._out[-1]))
            ic = float(np.clip(next_in_ch, self._in[0], self._in[-1]))
            oi_hi = int(np.searchsorted(self._out, oc, side="right"))
            oi_lo = max(0, min(oi_hi - 1, len(self._out) - 1))
            oi_hi = min(oi_lo + 1, len(self._out) - 1)
            ii_hi = int(np.searchsorted(self._in, ic, side="right"))
            ii_lo = max(0, min(ii_hi - 1, len(self._in) - 1))
            ii_hi = min(ii_lo + 1, len(self._in) - 1)

            wt_o = 0.0 if oi_hi == oi_lo else (oc - self._out[oi_lo]) / (self._out[oi_hi] - self._out[oi_lo])
            wt_i = 0.0 if ii_hi == ii_lo else (ic - self._in[ii_lo]) / (self._in[ii_hi] - self._in[ii_lo])
            v00 = self._arr[oi_lo, ii_lo]
            v10 = self._arr[oi_hi, ii_lo]
            v01 = self._arr[oi_lo, ii_hi]
            v11 = self._arr[oi_hi, ii_hi]
            top = v00 * (1.0 - wt_o) + v10 * wt_o
            bot = v01 * (1.0 - wt_o) + v11 * wt_o
            return float(top * (1.0 - wt_i) + bot * wt_i)
        raise ValueError(f"Unknown lookup mode '{mode}'. Use 'ceil', 'nearest', or 'linear'.")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "out_channels": [int(v) for v in self.out_channels],
            "latency_ms": self._arr.tolist(),
            "base_overhead_ms": float(self.base_overhead_ms),
        }
        if self.in_channels is not None:
            payload["in_channels"] = [int(v) for v in self.in_channels]
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PairLatencyTable":
        return cls(
            out_channels=[int(v) for v in data["out_channels"]],
            in_channels=[int(v) for v in data["in_channels"]] if data.get("in_channels") is not None else None,
            latency_ms=data["latency_ms"],
            base_overhead_ms=float(data.get("base_overhead_ms", 0.0)),
        )


class LatencyLUT(ABC):
    """Abstract interface shared by real measured LUTs and mock step LUTs."""

    tile_step: int
    metadata: dict[str, Any]

    @abstractmethod
    def get_pair_latency(self, layer_id: str, out_ch: int, next_in_ch: int | None = None) -> float:
        """Return latency (ms) for layer_id output width + downstream input width.

        When next_in_ch is None, assumes a coupled channel group (next_in_ch == out_ch).
        """

    def get_base_overhead(self, layer_id: str) -> float:
        """Return fixed launch/overhead latency (ms) independent of channel width."""
        return 0.0

    def has_layer(self, layer_id: str) -> bool:
        """Whether layer_id is present in this LUT."""
        return True

    def estimate_network_latency(
        self,
        group_widths: Mapping[str, int],
        next_widths: Mapping[str, int] | None = None,
    ) -> float:
        """Instantaneous Phase 1 latency proxy: sum pairwise latencies across groups."""
        total_ms = 0.0
        for layer_id, out_ch in group_widths.items():
            nxt = next_widths.get(layer_id, out_ch) if next_widths is not None else out_ch
            total_ms += self.get_pair_latency(layer_id, int(out_ch), int(nxt))
        return float(total_ms)

    def compute_tile_costs(
        self,
        layer_id: str,
        abundances: Any,
        alive_mask: Any,
        tile_step: int | None = None,
        next_in_ch: int | None = None,
        subtract_base_overhead: bool = True,
        normalize_by: str = "alive",
    ) -> np.ndarray:
        """Compute normalized shared tile-based metabolic cost m_i for one group."""
        return compute_tile_costs(
            lut=self,
            layer_id=layer_id,
            abundances=abundances,
            alive_mask=alive_mask,
            tile_step=tile_step if tile_step is not None else self.tile_step,
            next_in_ch=next_in_ch,
            subtract_base_overhead=subtract_base_overhead,
            normalize_by=normalize_by,
        )

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Serialize the LUT to a JSON-compatible dictionary."""


@dataclass
class MockStepLatencyLUT(LatencyLUT):
    """Idealized step-function latency LUT for parallel development without hardware.

    Models L(w) = base_overhead_ms + ceil(w / tile_step) * tile_cost_ms.
    By default, output and next-layer input both share the coupled tile count.
    """

    tile_step: int = 16
    tile_cost_ms: float = 0.10
    base_overhead_ms: float = 0.05
    per_layer_scale: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(
        default_factory=lambda: {
            "kind": "mock_step",
            "device_name": "MOCK_IDEALIZED_TILE16",
            "runtime": "mock",
            "precision": "fp16",
            "unit": "ms",
        }
    )

    def __post_init__(self) -> None:
        if self.tile_step <= 0:
            raise ValueError(f"tile_step must be positive, got {self.tile_step}")
        if self.tile_cost_ms < 0 or self.base_overhead_ms < 0:
            raise ValueError("tile_cost_ms and base_overhead_ms must be non-negative.")

    def _scale(self, layer_id: str) -> float:
        return float(self.per_layer_scale.get(layer_id, 1.0))

    def get_base_overhead(self, layer_id: str) -> float:
        return float(self.base_overhead_ms * self._scale(layer_id))

    def get_pair_latency(self, layer_id: str, out_ch: int, next_in_ch: int | None = None) -> float:
        in_ch = int(out_ch if next_in_ch is None else next_in_ch)
        out_ch = int(out_ch)
        if out_ch <= 0 or in_ch <= 0:
            return 0.0
        scale = self._scale(layer_id)
        if out_ch == in_ch:
            n_tiles = math.ceil(out_ch / self.tile_step)
            return float(scale * (self.base_overhead_ms + n_tiles * self.tile_cost_ms))
        # Decoupled: half tile cost for output stage (layer l), half for input stage (layer l+1)
        out_tiles = math.ceil(out_ch / self.tile_step)
        in_tiles = math.ceil(in_ch / self.tile_step)
        return float(scale * (self.base_overhead_ms + 0.5 * (out_tiles + in_tiles) * self.tile_cost_ms))

    def to_dict(self) -> dict[str, Any]:
        meta = dict(self.metadata)
        meta["kind"] = "mock_step"
        return {
            "schema_version": "1.0",
            "metadata": meta,
            "tile_step": int(self.tile_step),
            "tile_cost_ms": float(self.tile_cost_ms),
            "base_overhead_ms": float(self.base_overhead_ms),
            "per_layer_scale": {k: float(v) for k, v in self.per_layer_scale.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MockStepLatencyLUT":
        return cls(
            tile_step=int(data.get("tile_step", 16)),
            tile_cost_ms=float(data.get("tile_cost_ms", 0.10)),
            base_overhead_ms=float(data.get("base_overhead_ms", 0.05)),
            per_layer_scale={str(k): float(v) for k, v in data.get("per_layer_scale", {}).items()},
            metadata=dict(data.get("metadata", {"kind": "mock_step", "unit": "ms"})),
        )


@dataclass
class JSONLatencyLUT(LatencyLUT):
    """Real measured pairwise latency LUT backed by per-layer grid tables.

    Attributes:
        pairs: Mapping layer_id (DepGraph group_id) -> PairLatencyTable.
        tile_step: Measured hardware tile/SIMD step (e.g., 16 on Tensor Core / AVX).
        lookup_mode: 'ceil' (conservative tile step), 'nearest', or 'linear'.
        metadata: Device, runtime (tensorrt / onnxruntime / openvino), precision, imgsz, batch.
    """

    pairs: dict[str, PairLatencyTable]
    tile_step: int = 16
    lookup_mode: str = "ceil"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.tile_step <= 0:
            raise ValueError(f"tile_step must be positive, got {self.tile_step}")
        if self.lookup_mode not in {"ceil", "nearest", "linear"}:
            raise ValueError(f"Invalid lookup_mode '{self.lookup_mode}'.")
        self.metadata.setdefault("kind", "measured_json")
        self.metadata.setdefault("unit", "ms")

    def has_layer(self, layer_id: str) -> bool:
        return layer_id in self.pairs

    def get_base_overhead(self, layer_id: str) -> float:
        if layer_id not in self.pairs:
            raise KeyError(f"Layer '{layer_id}' not found in LUT.")
        return float(self.pairs[layer_id].base_overhead_ms)

    def get_pair_latency(self, layer_id: str, out_ch: int, next_in_ch: int | None = None) -> float:
        if layer_id not in self.pairs:
            raise KeyError(f"Layer '{layer_id}' not found in LUT. Available keys sample: {list(self.pairs)[:5]}")
        in_ch = int(out_ch if next_in_ch is None else next_in_ch)
        return self.pairs[layer_id].query(int(out_ch), in_ch, mode=self.lookup_mode)

    def to_dict(self) -> dict[str, Any]:
        meta = dict(self.metadata)
        meta["kind"] = "measured_json"
        return {
            "schema_version": "1.0",
            "metadata": meta,
            "tile_step": int(self.tile_step),
            "lookup_mode": self.lookup_mode,
            "pairs": {lid: table.to_dict() for lid, table in sorted(self.pairs.items())},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "JSONLatencyLUT":
        pairs = {str(lid): PairLatencyTable.from_dict(tbl) for lid, tbl in data["pairs"].items()}
        return cls(
            pairs=pairs,
            tile_step=int(data.get("tile_step", 16)),
            lookup_mode=str(data.get("lookup_mode", "ceil")),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class ConvLatencyTable:
    """Measured 2D latency grid (in_channels x out_channels -> ms) for one convolution.

    Supports both aligned multiples of `tile_step` and misaligned widths so CPU
    SIMD misalignment penalties (e.g., 57 ch slower than 64 ch) are preserved.
    """

    in_channels: list[int]
    out_channels: list[int]
    latency_ms: list[list[float]]
    base_overhead_ms: float = 0.0

    def __post_init__(self) -> None:
        if len(self.in_channels) == 0 or len(self.out_channels) == 0:
            raise ValueError("in_channels and out_channels must be non-empty.")
        if any(self.in_channels[i] >= self.in_channels[i + 1] for i in range(len(self.in_channels) - 1)):
            raise ValueError("in_channels must be strictly ascending.")
        if any(self.out_channels[i] >= self.out_channels[i + 1] for i in range(len(self.out_channels) - 1)):
            raise ValueError("out_channels must be strictly ascending.")
        arr = np.asarray(self.latency_ms, dtype=np.float64)
        expected = (len(self.in_channels), len(self.out_channels))
        if arr.ndim != 2 or arr.shape != expected:
            raise ValueError(f"2D latency_ms shape {arr.shape} must match {expected}.")
        self._arr = arr
        self._in = np.asarray(self.in_channels, dtype=np.int64)
        self._out = np.asarray(self.out_channels, dtype=np.int64)

    @staticmethod
    def _pick_index(xs: np.ndarray, x: int, mode: str, tile_step: int) -> int:
        if mode == "ceil":
            return min(int(np.searchsorted(xs, x, side="left")), len(xs) - 1)
        if mode == "nearest":
            return int(np.argmin(np.abs(xs - x)))
        if mode == "aligned_aware":
            # Exact hit takes priority.
            exact = np.flatnonzero(xs == x)
            if exact.size > 0:
                return int(exact[0])
            # Match alignment class (multiple of tile_step vs misaligned) when available,
            # so misaligned queries hit misaligned probes instead of snapping to a faster aligned width.
            want_aligned = (x % tile_step == 0) if tile_step > 1 else True
            same_class = np.flatnonzero((xs % tile_step == 0) == want_aligned) if tile_step > 1 else np.arange(len(xs))
            pool = same_class if same_class.size > 0 else np.arange(len(xs))
            best = pool[int(np.argmin(np.abs(xs[pool] - x)))]
            return int(best)
        raise ValueError(f"Unknown lookup mode '{mode}'. Use 'aligned_aware', 'nearest', 'ceil', or 'linear'.")

    def query(self, in_ch: int, out_ch: int, mode: str = "aligned_aware", tile_step: int = 8) -> float:
        """Query measured latency (ms) for (in_ch, out_ch)."""
        if in_ch <= 0 or out_ch <= 0:
            return 0.0
        if mode == "linear":
            ic = float(np.clip(in_ch, self._in[0], self._in[-1]))
            oc = float(np.clip(out_ch, self._out[0], self._out[-1]))
            ii_hi = int(np.searchsorted(self._in, ic, side="right"))
            ii_lo = max(0, min(ii_hi - 1, len(self._in) - 1))
            ii_hi = min(ii_lo + 1, len(self._in) - 1)
            oi_hi = int(np.searchsorted(self._out, oc, side="right"))
            oi_lo = max(0, min(oi_hi - 1, len(self._out) - 1))
            oi_hi = min(oi_lo + 1, len(self._out) - 1)
            wt_i = 0.0 if ii_hi == ii_lo else (ic - self._in[ii_lo]) / (self._in[ii_hi] - self._in[ii_lo])
            wt_o = 0.0 if oi_hi == oi_lo else (oc - self._out[oi_lo]) / (self._out[oi_hi] - self._out[oi_lo])
            v00 = self._arr[ii_lo, oi_lo]
            v10 = self._arr[ii_hi, oi_lo]
            v01 = self._arr[ii_lo, oi_hi]
            v11 = self._arr[ii_hi, oi_hi]
            top = v00 * (1.0 - wt_i) + v10 * wt_i
            bot = v01 * (1.0 - wt_i) + v11 * wt_i
            return float(top * (1.0 - wt_o) + bot * wt_o)

        ii = self._pick_index(self._in, int(in_ch), mode=mode, tile_step=tile_step)
        oi = self._pick_index(self._out, int(out_ch), mode=mode, tile_step=tile_step)
        return float(self._arr[ii, oi])

    def to_dict(self) -> dict[str, Any]:
        return {
            "in_channels": [int(v) for v in self.in_channels],
            "out_channels": [int(v) for v in self.out_channels],
            "latency_ms": self._arr.tolist(),
            "base_overhead_ms": float(self.base_overhead_ms),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ConvLatencyTable":
        return cls(
            in_channels=[int(v) for v in data["in_channels"]],
            out_channels=[int(v) for v in data["out_channels"]],
            latency_ms=data["latency_ms"],
            base_overhead_ms=float(data.get("base_overhead_ms", 0.0)),
        )


@dataclass
class PerConvLatencyLUT(LatencyLUT):
    """Per-convolution latency LUT keyed by conv module name: (conv_name, in_ch, out_ch) -> ms.

    Whole-network latency is a direct sum over all convolutions using
    `group_map.conv_widths(alive_counts)`, avoiding double-counting and handling
    concatenations cleanly. Call `bind_group_map(group_map)` so `get_pair_latency`
    and `compute_tile_costs` can evaluate per-group local latency over affected convs.
    """

    convs: dict[str, ConvLatencyTable]
    tile_step: int = 8
    lookup_mode: str = "aligned_aware"
    metadata: dict[str, Any] = field(default_factory=dict)
    group_map: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.tile_step <= 0:
            raise ValueError(f"tile_step must be positive, got {self.tile_step}")
        if self.lookup_mode not in {"aligned_aware", "nearest", "ceil", "linear"}:
            raise ValueError(f"Invalid lookup_mode '{self.lookup_mode}'.")
        self.metadata.setdefault("kind", "per_conv_json")
        self.metadata.setdefault("unit", "ms")

    def bind_group_map(self, group_map: Any) -> "PerConvLatencyLUT":
        """Attach a DepGraphGroupMap for group-level latency queries and network sums."""
        self.group_map = group_map
        return self

    def has_layer(self, layer_id: str) -> bool:
        if layer_id in self.convs:
            return True
        if self.group_map is not None and layer_id in self.group_map.group_by_id:
            return True
        return False

    def get_conv_latency(self, conv_name: str, in_ch: int, out_ch: int) -> float:
        """Return measured latency (ms) for a single convolution at (in_ch, out_ch)."""
        if conv_name not in self.convs:
            raise KeyError(
                f"Convolution '{conv_name}' not found in PerConvLatencyLUT. "
                f"Available sample: {list(self.convs)[:5]}"
            )
        return self.convs[conv_name].query(
            int(in_ch), int(out_ch), mode=self.lookup_mode, tile_step=self.tile_step
        )

    def get_base_overhead(self, layer_id: str) -> float:
        if self.group_map is not None and layer_id in self.group_map.group_by_id:
            g = self.group_map.get(layer_id)
            affected = set(g.member_names) | set(g.next_layer_names)
            return float(sum(self.convs[n].base_overhead_ms for n in affected if n in self.convs))
        if layer_id in self.convs:
            return float(self.convs[layer_id].base_overhead_ms)
        return 0.0

    def get_group_local_latency(
        self,
        group_id: str,
        width: int,
        group_widths: Mapping[str, int] | None = None,
    ) -> float:
        """Sum latencies of all convolutions whose in_ch or out_ch depends on `group_id`."""
        if self.group_map is None:
            raise RuntimeError("PerConvLatencyLUT requires bind_group_map(group_map) for group queries.")
        g = self.group_map.get(group_id)
        widths = dict(group_widths) if group_widths is not None else {}
        widths[group_id] = int(width)
        conv_w = self.group_map.conv_widths(widths)
        affected = list(dict.fromkeys([*g.member_names, *g.next_layer_names]))
        total = 0.0
        for cname in affected:
            if cname in self.convs and cname in conv_w:
                c_in, c_out = conv_w[cname]
                total += self.get_conv_latency(cname, c_in, c_out)
        return float(total)

    def get_pair_latency(self, layer_id: str, out_ch: int, next_in_ch: int | None = None) -> float:
        """Group-level or single-conv latency (ms) implementing the LatencyLUT contract."""
        if self.group_map is not None and layer_id in self.group_map.group_by_id:
            return self.get_group_local_latency(layer_id, int(out_ch))
        if layer_id in self.convs:
            tbl = self.convs[layer_id]
            in_ch = int(tbl.in_channels[-1] if next_in_ch is None else next_in_ch)
            return self.get_conv_latency(layer_id, in_ch, int(out_ch))
        raise KeyError(
            f"Layer '{layer_id}' not found in PerConvLatencyLUT "
            "(bind_group_map() may be required for group_id queries)."
        )

    def estimate_network_latency(
        self,
        group_widths: Mapping[str, int],
        next_widths: Mapping[str, int] | None = None,
        group_map: Any = None,
    ) -> float:
        """Instantaneous whole-network latency proxy: sum per-conv latencies without double-counting."""
        gm = group_map if group_map is not None else self.group_map
        if gm is None:
            raise RuntimeError(
                "PerConvLatencyLUT.estimate_network_latency() requires a DepGraphGroupMap "
                "(pass group_map=... or call bind_group_map(group_map))."
            )
        conv_w = gm.conv_widths(group_widths)
        total_ms = 0.0
        for cname, (c_in, c_out) in conv_w.items():
            if cname in self.convs:
                total_ms += self.get_conv_latency(cname, c_in, c_out)
        return float(total_ms)

    def to_dict(self) -> dict[str, Any]:
        meta = dict(self.metadata)
        meta["kind"] = "per_conv_json"
        return {
            "schema_version": "2.0",
            "metadata": meta,
            "tile_step": int(self.tile_step),
            "lookup_mode": self.lookup_mode,
            "convs": {cname: tbl.to_dict() for cname, tbl in sorted(self.convs.items())},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PerConvLatencyLUT":
        convs = {str(cname): ConvLatencyTable.from_dict(tbl) for cname, tbl in data["convs"].items()}
        return cls(
            convs=convs,
            tile_step=int(data.get("tile_step", 8)),
            lookup_mode=str(data.get("lookup_mode", "aligned_aware")),
            metadata=dict(data.get("metadata", {})),
        )


def compute_tile_costs(
    lut: LatencyLUT,
    layer_id: str,
    abundances: Any,
    alive_mask: Any,
    tile_step: int = 16,
    next_in_ch: int | None = None,
    subtract_base_overhead: bool = True,
    normalize_by: str = "alive",
) -> np.ndarray:
    """Compute per-channel shared tile-based metabolic cost m_i (Manual Sec. 10, Fig. 14).

    Algorithm:
      1. Rank alive channels by descending abundance N_i (stable tie-break by index).
      2. Pack ranked alive channels into tiles of size `tile_step`.
      3. Marginal cost of tile b = max(0, L((b+1)*T) - L(b*T)), where L(0) is either
         the layer's fixed overhead (if subtract_base_overhead=True) or 0.0.
      4. Each channel in tile b pays (tile_cost_b / occupancy_b) / ref_latency.
         Dead channels get m_i = 0.0.

    For 17 alive channels with T=16 and uniform marginal tile costs:
      - Ranks 0..15 share tile 0 (16 channels -> each pays 1/16 of tile 0).
      - Rank 16 sits alone in tile 1 (1 channel -> pays the entire tile 1).
    Sum of m_i over alive channels equals 1.0 when marginal tile costs are non-decreasing.

    Args:
        lut: LatencyLUT instance (real or mock).
        layer_id: DepGraph group_id.
        abundances: 1D array/tensor of channel abundances N_i.
        alive_mask: 1D bool array/tensor (True = alive, False = dead).
        tile_step: Tile/SIMD alignment step T (default 16).
        next_in_ch: Optional fixed downstream input channels. If None, uses coupled width.
        subtract_base_overhead: Exclude fixed kernel launch overhead from tile 0's marginal cost.
        normalize_by: 'alive' (current pair latency over alive tiles) or 'full' (full width N).

    Returns:
        1D float64 numpy array m of shape (num_channels,).
    """
    if tile_step <= 0:
        raise ValueError(f"tile_step must be positive, got {tile_step}")
    n_vec = _to_numpy_1d(abundances, dtype=np.float64)
    mask = _to_numpy_1d(alive_mask, dtype=bool)
    if n_vec.shape != mask.shape:
        raise ValueError(f"abundances shape {n_vec.shape} does not match alive_mask shape {mask.shape}.")

    total_ch = int(n_vec.shape[0])
    costs = np.zeros(total_ch, dtype=np.float64)
    alive_idx = np.flatnonzero(mask)
    k_alive = int(alive_idx.size)
    if k_alive == 0:
        return costs

    # Stable descending sort by abundance; ties broken by ascending original channel index
    order = np.argsort(-n_vec[alive_idx], kind="mergesort")
    ranked_idx = alive_idx[order]

    n_tiles = math.ceil(k_alive / tile_step)
    base_oh = lut.get_base_overhead(layer_id) if subtract_base_overhead else 0.0

    prev_lat = base_oh
    raw_costs = np.zeros(total_ch, dtype=np.float64)
    for tile_i in range(n_tiles):
        start = tile_i * tile_step
        end = min(start + tile_step, k_alive)
        occ = end - start
        # Evaluate at the actual width `end` rather than `(tile_i + 1) * tile_step`:
        # identical on step-function LUTs, but avoids creating artificial steps on linear curves.
        tile_width = end
        cur_lat = lut.get_pair_latency(layer_id, tile_width, next_in_ch)
        delta = max(0.0, cur_lat - prev_lat)
        prev_lat = max(prev_lat, cur_lat)
        raw_costs[ranked_idx[start:end]] = delta / float(occ)

    if normalize_by == "alive":
        ref_lat = float(raw_costs.sum())
    elif normalize_by == "full":
        full_tiles = math.ceil(total_ch / tile_step) * tile_step
        ref_lat = max(0.0, lut.get_pair_latency(layer_id, full_tiles, next_in_ch) - base_oh)
    else:
        raise ValueError(f"Unknown normalize_by '{normalize_by}'. Use 'alive' or 'full'.")

    if ref_lat > 1e-12:
        costs = raw_costs / ref_lat
    return costs


def save_lut(lut: LatencyLUT, path: str | Path) -> Path:
    """Save a LatencyLUT (mock or measured) to JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(lut.to_dict(), f, indent=2)
    return out_path


def load_lut(path: str | Path) -> LatencyLUT:
    """Load a LatencyLUT (mock or measured) from JSON."""
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    kind = data.get("metadata", {}).get("kind")
    if kind == "per_conv_json" or "convs" in data:
        return PerConvLatencyLUT.from_dict(data)
    if kind == "mock_step" or ("pairs" not in data and "tile_cost_ms" in data):
        return MockStepLatencyLUT.from_dict(data)
    if "pairs" in data:
        return JSONLatencyLUT.from_dict(data)
    raise ValueError(f"Unrecognized LUT JSON schema in {in_path}")
