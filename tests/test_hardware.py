"""Unit tests for hardware profiling backends and step detection (no model download needed)."""

import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.hardware import (
    ConvSpec,
    ONNXRuntimeBackend,
    TensorRTBackend,
    build_channel_grid,
    build_conv_block,
    detect_latency_steps,
    export_module_to_onnx,
    extract_conv_specs,
    save_step_sweep,
    select_representative_convs,
    sweep_conv_channels,
)


def _sample_spec() -> ConvSpec:
    return ConvSpec(
        name="model.2.cv1.conv",
        in_channels=16,
        out_channels=16,
        kernel_size=(3, 3),
        stride=(1, 1),
        padding=(1, 1),
        groups=1,
        dilation=(1, 1),
        input_h=16,
        input_w=16,
        has_bn=True,
        has_act=True,
    )


def test_build_conv_block_and_onnx_export(tmp_path):
    spec = _sample_spec()
    block = build_conv_block(spec, in_channels=16, out_channels=24)
    x = torch.randn(1, 16, 16, 16)
    y = block(x)
    assert y.shape == (1, 24, 16, 16)

    onnx_path = export_module_to_onnx(block, x, tmp_path / "conv.onnx")
    assert onnx_path.exists() and onnx_path.stat().st_size > 0


def test_onnxruntime_backend_benchmarks_conv(tmp_path):
    spec = _sample_spec()
    backend = ONNXRuntimeBackend(device="cpu", intra_op_threads=1)
    records = sweep_conv_channels(
        spec,
        backend,
        widths=[8, 16],
        vary="out",
        warmup=2,
        runs=5,
        tmp_dir=tmp_path,
    )
    assert len(records) == 2
    assert all(r["median_ms"] > 0 and np.isfinite(r["median_ms"]) for r in records)

    json_path, csv_path = save_step_sweep(
        tmp_path / "out",
        metadata={"runtime": "onnxruntime"},
        layer_results=[{"spec": spec.to_dict(), "records": records, "analysis": {}}],
    )
    assert json_path.exists() and csv_path.exists()


@pytest.mark.parametrize("true_step", [8, 16, 32])
def test_detect_latency_steps_identifies_tile_step(true_step):
    widths = list(range(1, 129))
    latencies = [0.2 + 0.1 * math.ceil(w / true_step) for w in widths]
    res = detect_latency_steps(widths, latencies)
    assert res["detected_tile_step"] == true_step
    assert res["verdict"] == "clear_steps"


def test_detect_latency_steps_flags_smooth_curve():
    widths = list(range(1, 129))
    latencies = [0.1 + 0.01 * w for w in widths]
    res = detect_latency_steps(widths, latencies)
    assert res["verdict"] == "smooth_or_noisy"


def test_extract_and_select_representative_convs():
    class TinyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv2d(3, 16, 3, stride=2, padding=1)
            self.c1 = nn.Conv2d(16, 32, 3, stride=1, padding=1)
            self.c2 = nn.Conv2d(32, 32, 1, stride=1, padding=0)
            self.down = nn.Conv2d(32, 64, 3, stride=2, padding=1)
            self.c3 = nn.Conv2d(64, 64, 3, stride=1, padding=1)

        def forward(self, x):
            return self.c3(self.down(self.c2(self.c1(self.stem(x)))))

    specs = extract_conv_specs(TinyNet(), imgsz=32, batch=1)
    assert len(specs) == 5
    rep = select_representative_convs(specs, max_layers=3)
    assert len(rep) == 3
    assert all(s.in_channels >= 16 for s in rep)


def test_tensorrt_backend_raises_cleanly_without_cuda():
    if not torch.cuda.is_available():
        with pytest.raises((RuntimeError, ImportError)):
            TensorRTBackend()


def test_build_channel_grid_includes_aligned_and_misaligned():
    grid = build_channel_grid(64, tile_step=8, include_misaligned=True, max_aligned_points=8)
    assert grid == sorted(set(grid))
    assert 8 in grid and 64 in grid
    assert any(w % 8 != 0 for w in grid)
    assert build_channel_grid(3, tile_step=8, fixed=True) == [3]
