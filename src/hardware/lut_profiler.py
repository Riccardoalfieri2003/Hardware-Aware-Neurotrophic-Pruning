"""Per-convolution LUT profiler and whole-network validation (Phase 2, Person A).

Measures every unique convolution operator signature across a 2D (in_ch, out_ch)
grid containing BOTH aligned multiples of `tile_step` AND misaligned probes (so
CPU SIMD misalignment penalties like 57 ch > 64 ch are captured accurately).

Measurements run in randomized order across multiple rounds (mitigating thermal
throttling and background drift) and deduplicate identical conv signatures.
"""

from __future__ import annotations

import copy
import math
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from src.common.depgraph import DepGraphGroupMap, prepare_model
from src.common.lut import ConvLatencyTable, PerConvLatencyLUT
from src.common.pruning import PruningMask, apply_physical_pruning

from .runtime import (
    ConvSpec,
    RuntimeBackend,
    build_conv_block,
    export_module_to_onnx,
    extract_conv_specs,
    get_hardware_info,
)


def build_channel_grid(
    max_ch: int,
    tile_step: int = 8,
    include_misaligned: bool = True,
    max_aligned_points: int = 12,
    fixed: bool = False,
) -> list[int]:
    """Build a strictly ascending width grid up to `max_ch` including misaligned probes.

    When `fixed=True` (e.g., stem input `in_ch=3` or fixed Detect outputs), returns `[max_ch]`.
    Otherwise selects aligned multiples of `tile_step` (subsampled uniformly if there are
    more than `max_aligned_points`, always keeping `tile_step` and `max_ch`), plus
    misaligned `+1` probes (`w + 1` or `max_ch - 1`) so misaligned-width penalties are measured.
    """
    max_ch = int(max_ch)
    if fixed or max_ch <= 1:
        return [max_ch]

    aligned = list(range(tile_step, max_ch + 1, tile_step))
    if not aligned:
        aligned = [max_ch]
    elif len(aligned) > max_aligned_points:
        idx = np.unique(np.round(np.linspace(0, len(aligned) - 1, max_aligned_points)).astype(int))
        aligned = [aligned[int(i)] for i in idx]
    if max_ch not in aligned:
        aligned.append(max_ch)

    grid: set[int] = set(aligned)
    if include_misaligned and tile_step > 1:
        # Include 1 channel and one misaligned probe (+1) inside each interval between aligned points
        if 1 < max_ch:
            grid.add(1)
        for w in aligned:
            if w + 1 < max_ch and (w + 1) % tile_step != 0:
                grid.add(w + 1)
        if max_ch - 1 >= 1 and (max_ch - 1) % tile_step != 0:
            grid.add(max_ch - 1)

    return sorted(grid)


def _conv_signature(spec: ConvSpec) -> tuple[Any, ...]:
    """Operator signature ignoring channel counts (used to deduplicate identical convs)."""
    return (
        spec.kernel_size,
        spec.stride,
        spec.padding,
        spec.groups,
        spec.dilation,
        spec.input_h,
        spec.input_w,
        spec.has_bn,
        spec.has_act,
    )


def _prunable_axes(
    specs: Sequence[ConvSpec],
    group_map: DepGraphGroupMap,
) -> tuple[set[str], set[str]]:
    """Return (prunable_in_convs, prunable_out_convs) from the DepGraphGroupMap."""
    prunable_in: set[str] = set()
    prunable_out: set[str] = set()
    for g in group_map.groups:
        prunable_out.update(g.member_names)
        prunable_in.update(g.next_layer_names)
    return prunable_in, prunable_out


def profile_per_conv_lut(
    model: nn.Module,
    group_map: DepGraphGroupMap,
    backend: RuntimeBackend,
    imgsz: int = 640,
    batch: int = 1,
    tile_step: int = 8,
    include_misaligned: bool = True,
    max_aligned_points: int = 8,
    rounds: int = 3,
    warmup: int = 5,
    runs: int = 12,
    stat: str = "p10",
    seed: int = 0,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> PerConvLatencyLUT:
    """Measure a full PerConvLatencyLUT for `model` on `backend`.

    Deduplicates convolutions that share the exact same operator signature and
    benchmarks all (signature, in_ch, out_ch) pairs in randomized order across
    `rounds` rounds, taking the median across rounds of each round's `stat`
    ('p10' or 'median') latency.
    """
    if stat not in {"p10", "median", "mean"}:
        raise ValueError(f"stat must be 'p10', 'median', or 'mean', got '{stat}'.")

    prepared = prepare_model(model).eval()
    specs = extract_conv_specs(prepared, imgsz=imgsz, batch=batch)
    prunable_in, prunable_out = _prunable_axes(specs, group_map)

    # Plan per-conv grids and deduplicate identical (op_sig, in_ch, out_ch) jobs.
    conv_grids: dict[str, tuple[ConvSpec, list[int], list[int]]] = {}
    unique_jobs: dict[tuple[Any, int, int], ConvSpec] = {}

    for spec in specs:
        in_grid = build_channel_grid(
            spec.in_channels,
            tile_step=tile_step,
            include_misaligned=include_misaligned,
            max_aligned_points=max_aligned_points,
            fixed=(spec.name not in prunable_in),
        )
        out_grid = build_channel_grid(
            spec.out_channels,
            tile_step=tile_step,
            include_misaligned=include_misaligned,
            max_aligned_points=max_aligned_points,
            fixed=(spec.name not in prunable_out),
        )
        conv_grids[spec.name] = (spec, in_grid, out_grid)
        sig = _conv_signature(spec)
        for c_in in in_grid:
            for c_out in out_grid:
                key = (sig, c_in, c_out)
                if key not in unique_jobs:
                    unique_jobs[key] = spec

    job_keys = list(unique_jobs.keys())
    rng = np.random.default_rng(seed)
    measurements: dict[tuple[Any, int, int], list[float]] = {k: [] for k in job_keys}

    t0 = time.perf_counter()
    total_evals = len(job_keys) * rounds
    done = 0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        # Export each unique ONNX graph once, then time in randomized order across rounds.
        onnx_paths: dict[tuple[Any, int, int], tuple[Path, tuple[int, ...]]] = {}
        for idx, key in enumerate(job_keys):
            sig, c_in, c_out = key
            spec = unique_jobs[key]
            block = build_conv_block(spec, in_channels=c_in, out_channels=c_out)
            inp_shape = (int(batch), int(c_in), spec.input_h, spec.input_w)
            p = tmp_path / f"job_{idx}.onnx"
            export_module_to_onnx(block, torch.zeros(inp_shape), p)
            onnx_paths[key] = (p, inp_shape)

        for r in range(rounds):
            order = rng.permutation(len(job_keys))
            for j in order:
                key = job_keys[int(j)]
                p, inp_shape = onnx_paths[key]
                timing = backend.benchmark_onnx(p, inp_shape, warmup=warmup, runs=runs)
                val = getattr(timing, f"{stat}_ms")
                measurements[key].append(float(val))
                done += 1
                if progress_cb is not None and (done % max(1, total_evals // 20) == 0 or done == total_evals):
                    progress_cb(done, total_evals, f"round {r + 1}/{rounds}")

    convs: dict[str, ConvLatencyTable] = {}
    for cname, (spec, in_grid, out_grid) in conv_grids.items():
        sig = _conv_signature(spec)
        mat = np.zeros((len(in_grid), len(out_grid)), dtype=np.float64)
        for ii, c_in in enumerate(in_grid):
            for oi, c_out in enumerate(out_grid):
                mat[ii, oi] = float(np.median(measurements[(sig, c_in, c_out)]))
        convs[cname] = ConvLatencyTable(
            in_channels=in_grid,
            out_channels=out_grid,
            latency_ms=mat.tolist(),
            base_overhead_ms=0.0,
        )

    lut = PerConvLatencyLUT(
        convs=convs,
        tile_step=int(tile_step),
        lookup_mode="aligned_aware",
        metadata={
            "kind": "per_conv_json",
            "runtime": backend.name,
            "device": backend.device,
            "imgsz": int(imgsz),
            "batch": int(batch),
            "tile_step": int(tile_step),
            "include_misaligned": bool(include_misaligned),
            "max_aligned_points": int(max_aligned_points),
            "rounds": int(rounds),
            "warmup": int(warmup),
            "runs": int(runs),
            "stat": stat,
            "unique_conv_configs": len(job_keys),
            "total_convs": len(convs),
            "profile_elapsed_s": round(time.perf_counter() - t0, 2),
            "hardware": get_hardware_info(),
            "unit": "ms",
        },
    )
    lut.bind_group_map(group_map)
    return lut


def validate_lut_against_network(
    model: nn.Module,
    group_map: DepGraphGroupMap,
    lut: PerConvLatencyLUT,
    backend: RuntimeBackend,
    imgsz: int = 640,
    batch: int = 1,
    rounds: int = 5,
    warmup: int = 3,
    runs: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    """Validate `lut.estimate_network_latency` against real physically-pruned full networks.

    Tests dense, aligned uniform, misaligned uniform (+/- 1), and random per-group masks
    measured in randomized order within each round. Reports Pearson r, Spearman rho,
    mean absolute percentage error (MAPE), and a linear fit (slope, intercept for non-conv overhead).
    """
    rng = np.random.default_rng(seed)
    prepared = prepare_model(model).eval()
    small = torch.zeros(1, 3, 64, 64)
    full_x = torch.zeros(int(batch), 3, int(imgsz), int(imgsz))

    def _make_mask(keep_fn: Callable[[int], int]) -> PruningMask:
        m = PruningMask.all_alive(group_map)
        for g in group_map:
            k = max(1, min(g.num_channels, int(keep_fn(g.num_channels))))
            m.masks[g.group_id][k:] = False
        return m

    def _round_up_t(frac: float) -> Callable[[int], int]:
        t = lut.tile_step
        return lambda n: min(n, max(t, math.ceil(frac * n / t) * t))

    rand_widths = {
        g.group_id: int(rng.integers(max(1, g.num_channels // 4), g.num_channels + 1))
        for g in group_map
    }
    rand_mask = PruningMask.all_alive(group_map)
    for gid, k in rand_widths.items():
        rand_mask.masks[gid][k:] = False

    cases: dict[str, PruningMask] = {
        "dense": PruningMask.all_alive(group_map),
        "uniform_75_aligned": _make_mask(_round_up_t(0.75)),
        "uniform_75_plus1": _make_mask(lambda n: min(n, _round_up_t(0.75)(n) + 1)),
        "uniform_50_aligned": _make_mask(_round_up_t(0.50)),
        "uniform_50_minus1": _make_mask(lambda n: max(1, _round_up_t(0.50)(n) - 1)),
        "random_mixed": rand_mask,
    }

    lut_pred: dict[str, float] = {}
    measured: dict[str, list[float]] = {name: [] for name in cases}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        paths: dict[str, Path] = {}
        for idx, (name, mask) in enumerate(cases.items()):
            lut_pred[name] = lut.estimate_network_latency(mask.alive_counts(), group_map=group_map)
            net = apply_physical_pruning(copy.deepcopy(prepared), group_map, mask, small).eval()
            if hasattr(net, "model") and hasattr(net.model[-1], "export"):
                net.model[-1].export = True
                net.model[-1].format = "onnx"
            paths[name] = export_module_to_onnx(net, full_x, tmp_path / f"net_{idx}.onnx")

        names = list(cases.keys())
        for _ in range(rounds):
            for name in rng.permutation(names):
                t = backend.benchmark_onnx(paths[str(name)], tuple(full_x.shape), warmup=warmup, runs=runs)
                measured[str(name)].append(t.p10_ms)

    real_ms = np.array([float(np.median(measured[n])) for n in cases], dtype=np.float64)
    pred_ms = np.array([lut_pred[n] for n in cases], dtype=np.float64)

    pearson = float(np.corrcoef(pred_ms, real_ms)[0, 1]) if np.std(pred_ms) > 0 and np.std(real_ms) > 0 else float("nan")
    rank_pred = np.argsort(np.argsort(pred_ms)).astype(np.float64)
    rank_real = np.argsort(np.argsort(real_ms)).astype(np.float64)
    spearman = float(np.corrcoef(rank_pred, rank_real)[0, 1]) if np.std(rank_pred) > 0 else float("nan")
    mape = float(np.mean(np.abs(pred_ms - real_ms) / np.maximum(real_ms, 1e-9)))
    slope, intercept = np.polyfit(pred_ms, real_ms, 1) if np.std(pred_ms) > 0 else (1.0, 0.0)

    return {
        "pearson_r": pearson,
        "spearman_rho": spearman,
        "mape": mape,
        "linear_fit": {"slope": float(slope), "intercept_ms": float(intercept)},
        "cases": [
            {
                "name": name,
                "lut_ms": float(lut_pred[name]),
                "real_ms": float(np.median(measured[name])),
                "ratio_real_over_lut": float(np.median(measured[name]) / max(lut_pred[name], 1e-9)),
            }
            for name in cases
        ],
    }
