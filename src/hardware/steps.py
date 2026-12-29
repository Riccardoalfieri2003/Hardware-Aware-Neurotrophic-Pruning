"""Channel-width latency step sweep and Gate 1 step-size detection."""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .runtime import ConvSpec, RuntimeBackend, build_conv_block, export_module_to_onnx


def sweep_conv_channels(
    spec: ConvSpec,
    backend: RuntimeBackend,
    widths: Sequence[int],
    vary: str = "out",
    batch: int = 1,
    warmup: int = 20,
    runs: int = 50,
    rounds: int = 1,
    randomize: bool = False,
    seed: int = 0,
    tmp_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Measure median latency (ms) of `spec` across channel widths.

    Args:
        spec: Base convolution block specification.
        backend: Target inference runtime backend.
        widths: Channel counts to measure (e.g., range(1, 129)).
        vary: Which dimension to sweep: 'out' (out_channels), 'in' (in_channels), or 'both'.
        batch: Batch size (default 1 per Gate 1).
        warmup: Warmup iterations before timing.
        runs: Timed iterations per width.
        rounds: Number of repeated measurement rounds (recommended >= 3 with randomize=True).
        randomize: Shuffle width order within each round to reduce thermal/drift bias.
        seed: RNG seed for randomized ordering.
        tmp_dir: Optional directory for temporary ONNX files (uses a temp dir if None).
    """
    if vary not in {"out", "in", "both"}:
        raise ValueError(f"vary must be 'out', 'in', or 'both', got '{vary}'.")
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}.")

    width_list = [int(w) for w in widths]
    rng = np.random.default_rng(seed)

    per_width_med: dict[int, list[float]] = {w: [] for w in width_list}
    per_width_mean: dict[int, list[float]] = {w: [] for w in width_list}
    per_width_std: dict[int, list[float]] = {w: [] for w in width_list}
    per_width_p10: dict[int, list[float]] = {w: [] for w in width_list}
    per_width_p90: dict[int, list[float]] = {w: [] for w in width_list}

    with tempfile.TemporaryDirectory(dir=str(tmp_dir) if tmp_dir is not None else None) as td:
        td_path = Path(td)
        # Export each width once when running multiple rounds; clean up with temp dir.
        exported: dict[int, tuple[Path, tuple[int, ...], int, int]] = {}
        for w_int in width_list:
            c_in = w_int if vary in {"in", "both"} else spec.in_channels
            c_out = w_int if vary in {"out", "both"} else spec.out_channels
            block = build_conv_block(spec, in_channels=c_in, out_channels=c_out)
            input_shape = (int(batch), c_in, spec.input_h, spec.input_w)
            onnx_path = td_path / f"conv_{c_in}_{c_out}.onnx"
            export_module_to_onnx(block, torch.zeros(input_shape), onnx_path)
            exported[w_int] = (onnx_path, input_shape, c_in, c_out)

        for _ in range(rounds):
            order = rng.permutation(width_list).tolist() if randomize else width_list
            for w_int in order:
                onnx_path, input_shape, _c_in, _c_out = exported[w_int]
                timing = backend.benchmark_onnx(onnx_path, input_shape, warmup=warmup, runs=runs)
                per_width_med[w_int].append(timing.median_ms)
                per_width_mean[w_int].append(timing.mean_ms)
                per_width_std[w_int].append(timing.std_ms)
                per_width_p10[w_int].append(timing.p10_ms)
                per_width_p90[w_int].append(timing.p90_ms)

    records: list[dict[str, Any]] = []
    for w_int in width_list:
        _, _, c_in, c_out = exported[w_int]
        records.append(
            {
                "layer": spec.name,
                "vary": vary,
                "width": w_int,
                "in_channels": c_in,
                "out_channels": c_out,
                "median_ms": float(np.median(per_width_med[w_int])),
                "mean_ms": float(np.mean(per_width_mean[w_int])),
                "std_ms": float(np.mean(per_width_std[w_int])),
                "p10_ms": float(np.median(per_width_p10[w_int])),
                "p90_ms": float(np.median(per_width_p90[w_int])),
            }
        )
    return records


def detect_latency_steps(
    widths: Sequence[int],
    latencies_ms: Sequence[float],
    candidate_steps: Sequence[int] = (4, 8, 16, 32, 64),
) -> dict[str, Any]:
    """Analyze a width-vs-latency curve to detect hardware tile/SIMD step size T.

    For a true step function with tile size T, latency jumps occur when crossing a
    multiple of T (from w = m*T to w = m*T + 1), while widths inside a tile stay flat.
    We score each candidate T by the ratio of mean positive jump at tile boundaries
    (w % T == 1, w > 1) to mean positive jump at non-boundary widths.
    """
    w = np.asarray(widths, dtype=np.int64)
    y = np.asarray(latencies_ms, dtype=np.float64)
    if w.size != y.size or w.size < 4:
        raise ValueError("Need at least 4 matching (width, latency) points to detect steps.")

    order = np.argsort(w)
    w = w[order]
    y = y[order]

    # Only compare adjacent consecutive widths (dw == 1) for exact step-boundary detection
    dw = np.diff(w)
    dy = np.diff(y)
    consec = dw == 1
    w_hi = w[1:][consec]
    dy_consec = dy[consec]
    pos_dy = np.maximum(dy_consec, 0.0)

    total_gain = float(y[-1] - y[0])
    rel_gain = float(total_gain / max(y[0], 1e-9))

    candidate_scores: dict[int, dict[str, float]] = {}
    best_step: int | None = None
    best_contrast = 0.0

    for T in candidate_steps:
        if T <= 1 or w_hi.size == 0:
            continue
        is_boundary = (w_hi % T == 1) & (w_hi > 1)
        if is_boundary.sum() < 2 or (~is_boundary).sum() < 2:
            continue
        mean_b = float(pos_dy[is_boundary].mean())
        mean_nb = float(pos_dy[~is_boundary].mean())
        contrast = float(mean_b / (mean_nb + 1e-12))
        share = float(pos_dy[is_boundary].sum() / (pos_dy.sum() + 1e-12))
        candidate_scores[int(T)] = {
            "boundary_mean_jump_ms": mean_b,
            "non_boundary_mean_jump_ms": mean_nb,
            "contrast_ratio": contrast,
            "jump_share": share,
        }
        # Prefer the largest T whose boundary contrast is strong, or highest contrast overall
        if contrast > best_contrast:
            best_contrast = contrast
            best_step = int(T)

    if best_step is not None and best_contrast >= 3.0 and rel_gain >= 0.15:
        verdict = "clear_steps"
    elif best_step is not None and best_contrast >= 1.75 and rel_gain >= 0.10:
        verdict = "weak_steps"
    else:
        verdict = "smooth_or_noisy"

    return {
        "detected_tile_step": best_step,
        "best_contrast_ratio": float(best_contrast),
        "verdict": verdict,
        "min_ms": float(y.min()),
        "max_ms": float(y.max()),
        "start_ms": float(y[0]),
        "end_ms": float(y[-1]),
        "relative_gain": rel_gain,
        "candidates": candidate_scores,
    }


def save_step_sweep(
    out_dir: str | Path,
    metadata: dict[str, Any],
    layer_results: list[dict[str, Any]],
) -> tuple[Path, Path]:
    """Save step-sweep results as JSON (full metadata + analysis) and flat CSV."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "step_profile.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "layers": layer_results}, f, indent=2)

    csv_path = out / "step_profile.csv"
    fieldnames = [
        "layer", "vary", "width", "in_channels", "out_channels",
        "median_ms", "mean_ms", "std_ms", "p10_ms", "p90_ms",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for layer in layer_results:
            for row in layer["records"]:
                writer.writerow({k: row[k] for k in fieldnames})

    return json_path, csv_path


def plot_step_curves(
    layer_results: list[dict[str, Any]],
    out_path: str | Path,
    title: str = "Channel-Width Latency Step Profile",
) -> Path | None:
    """Save a PNG grid of width-vs-latency curves if matplotlib is available."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    n = len(layer_results)
    if n == 0:
        return None

    fig, axes = plt.subplots(n, 1, figsize=(10, 3.2 * n), squeeze=False)
    for idx, layer in enumerate(layer_results):
        ax = axes[idx, 0]
        recs = layer["records"]
        ws = [r["width"] for r in recs]
        med = [r["median_ms"] for r in recs]
        p10 = [r["p10_ms"] for r in recs]
        p90 = [r["p90_ms"] for r in recs]

        ax.plot(ws, med, linewidth=1.6, label="median (ms)")
        ax.fill_between(ws, p10, p90, alpha=0.2, label="p10-p90")

        analysis = layer.get("analysis", {})
        step = analysis.get("detected_tile_step")
        verdict = analysis.get("verdict", "")
        if step:
            for x_mark in range(step, max(ws) + 1, step):
                ax.axvline(x_mark, color="gray", linestyle="--", alpha=0.35, linewidth=0.8)

        spec = layer["spec"]
        ax.set_title(
            f"{spec['name']} | k={spec['kernel_size']} | {spec['input_h']}x{spec['input_w']} "
            f"| step={step} ({verdict}, contrast={analysis.get('best_contrast_ratio', 0):.2f})"
        )
        ax.set_xlabel("Channels")
        ax.set_ylabel("Latency (ms)")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper left", fontsize=8)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
