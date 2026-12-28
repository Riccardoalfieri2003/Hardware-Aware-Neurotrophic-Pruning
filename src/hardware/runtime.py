"""Target runtime export and median-latency benchmarking backends.

Benchmarks fused Conv+BN+SiLU blocks (and full models) inside the actual target
inference runtime rather than raw PyTorch:
  - ONNXRuntimeBackend: CPUExecutionProvider (or CUDAExecutionProvider)
  - OpenVINOBackend:    OpenVINO CPU runtime (optional dependency)
  - TensorRTBackend:    NVIDIA TensorRT FP16/FP32 engine (optional dependency)
"""

from __future__ import annotations

import platform
import time
import warnings
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from src.common.depgraph import unwrap_detection_model


@dataclass(frozen=True)
class ConvSpec:
    """Specification of a single YOLO Conv (+ optional BN + SiLU) block."""

    name: str
    in_channels: int
    out_channels: int
    kernel_size: tuple[int, int]
    stride: tuple[int, int]
    padding: tuple[int, int]
    groups: int
    dilation: tuple[int, int]
    input_h: int
    input_w: int
    has_bn: bool = True
    has_act: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TimingResult:
    """Summary statistics (milliseconds) from a repeated latency benchmark."""

    median_ms: float
    mean_ms: float
    std_ms: float
    p10_ms: float
    p90_ms: float
    runs: int
    warmup: int
    runtime: str
    device: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_hardware_info() -> dict[str, Any]:
    """Collect reproducible host hardware metadata for saved profiling artifacts."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        info["cuda_device"] = torch.cuda.get_device_name(0)
    return info


def build_conv_block(
    spec: ConvSpec,
    in_channels: int | None = None,
    out_channels: int | None = None,
) -> nn.Module:
    """Build a standalone eval-mode Conv (+ BN + SiLU) block matching `spec`."""
    c_in = int(spec.in_channels if in_channels is None else in_channels)
    c_out = int(spec.out_channels if out_channels is None else out_channels)
    groups = spec.groups
    if groups > 1:
        # Depthwise conv keeps groups == c_in == c_out; clamp otherwise to a valid divisor.
        groups = c_in if c_in == c_out else 1

    layers: list[nn.Module] = [
        nn.Conv2d(
            c_in,
            c_out,
            kernel_size=spec.kernel_size,
            stride=spec.stride,
            padding=spec.padding,
            dilation=spec.dilation,
            groups=groups,
            bias=not spec.has_bn,
        )
    ]
    if spec.has_bn:
        # Ultralytics YOLOv8 uses eps=1e-3, momentum=0.03
        layers.append(nn.BatchNorm2d(c_out, eps=1e-3, momentum=0.03))
    if spec.has_act:
        layers.append(nn.SiLU(inplace=True))
    return nn.Sequential(*layers).eval().float()


def export_module_to_onnx(
    module: nn.Module,
    example_input: torch.Tensor,
    onnx_path: str | Path,
    opset: int = 17,
) -> Path:
    """Export a PyTorch module to ONNX with static shapes for fast runtime timing."""
    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mod = module.eval().cpu().float()
    inp = example_input.detach().cpu().float()

    export_kwargs: dict[str, Any] = {
        "opset_version": opset,
        "input_names": ["input"],
        "output_names": ["output"],
        "do_constant_folding": True,
    }
    # PyTorch 2.6+ defaults to the dynamo exporter; force legacy TorchScript exporter
    # when supported because it is much faster for 100+ single-conv sweeps.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with torch.no_grad():
            try:
                torch.onnx.export(mod, inp, str(out_path), dynamo=False, **export_kwargs)
            except TypeError:
                torch.onnx.export(mod, inp, str(out_path), **export_kwargs)
    return out_path


def _summarize_times(
    times_ms: Sequence[float],
    warmup: int,
    runtime: str,
    device: str,
) -> TimingResult:
    arr = np.asarray(times_ms, dtype=np.float64)
    return TimingResult(
        median_ms=float(np.median(arr)),
        mean_ms=float(np.mean(arr)),
        std_ms=float(np.std(arr)),
        p10_ms=float(np.percentile(arr, 10)),
        p90_ms=float(np.percentile(arr, 90)),
        runs=int(arr.size),
        warmup=int(warmup),
        runtime=runtime,
        device=device,
    )


class RuntimeBackend(ABC):
    """Common interface for ONNX Runtime, OpenVINO, and TensorRT benchmarking."""

    name: str
    device: str

    @abstractmethod
    def benchmark_onnx(
        self,
        onnx_path: str | Path,
        input_shape: tuple[int, ...],
        warmup: int = 20,
        runs: int = 50,
    ) -> TimingResult:
        """Load an exported ONNX graph and measure median inference latency (ms)."""


class ONNXRuntimeBackend(RuntimeBackend):
    """ONNX Runtime backend (CPUExecutionProvider by default, or CUDAExecutionProvider)."""

    name = "onnxruntime"

    def __init__(
        self,
        device: str = "cpu",
        intra_op_threads: int | None = None,
        inter_op_threads: int = 1,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for ONNXRuntimeBackend. Install with: pip install onnxruntime"
            ) from exc
        self._ort = ort
        self.device = device.lower()
        self.intra_op_threads = intra_op_threads
        self.inter_op_threads = inter_op_threads

    def _providers(self) -> list[str]:
        if self.device.startswith("cuda"):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def benchmark_onnx(
        self,
        onnx_path: str | Path,
        input_shape: tuple[int, ...],
        warmup: int = 20,
        runs: int = 50,
    ) -> TimingResult:
        opts = self._ort.SessionOptions()
        opts.graph_optimization_level = self._ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if self.intra_op_threads is not None:
            opts.intra_op_num_threads = int(self.intra_op_threads)
        opts.inter_op_num_threads = int(self.inter_op_threads)
        opts.execution_mode = self._ort.ExecutionMode.ORT_SEQUENTIAL

        session = self._ort.InferenceSession(str(onnx_path), sess_options=opts, providers=self._providers())
        inp_name = session.get_inputs()[0].name
        x = np.random.default_rng(0).standard_normal(input_shape, dtype=np.float32)

        for _ in range(warmup):
            session.run(None, {inp_name: x})

        times_ms: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            session.run(None, {inp_name: x})
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        return _summarize_times(times_ms, warmup=warmup, runtime=self.name, device=self.device)


class OpenVINOBackend(RuntimeBackend):
    """Intel OpenVINO CPU backend (optional dependency: `pip install openvino`)."""

    name = "openvino"

    def __init__(
        self,
        device: str = "CPU",
        num_threads: int | None = None,
    ) -> None:
        try:
            import openvino as ov
        except ImportError as exc:
            raise ImportError(
                "openvino is required for OpenVINOBackend. Install with: pip install openvino"
            ) from exc
        self._ov = ov
        self._core = ov.Core()
        self.device = device.upper()
        self.num_threads = num_threads

    def benchmark_onnx(
        self,
        onnx_path: str | Path,
        input_shape: tuple[int, ...],
        warmup: int = 20,
        runs: int = 50,
    ) -> TimingResult:
        config: dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY"}
        if self.num_threads is not None:
            config["INFERENCE_NUM_THREADS"] = int(self.num_threads)

        compiled = self._core.compile_model(str(onnx_path), self.device, config)
        req = compiled.create_infer_request()
        inp_port = compiled.input(0)
        x = np.random.default_rng(0).standard_normal(input_shape, dtype=np.float32)

        for _ in range(warmup):
            req.infer({inp_port: x})

        times_ms: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            req.infer({inp_port: x})
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        return _summarize_times(times_ms, warmup=warmup, runtime=self.name, device=self.device)


class TensorRTBackend(RuntimeBackend):
    """NVIDIA TensorRT GPU backend (FP16 or FP32) timed with CUDA events.

    Requires `tensorrt` and a CUDA-enabled PyTorch installation (e.g., Colab T4/L4
    or local NVIDIA GPU).
    """

    name = "tensorrt"

    def __init__(
        self,
        device: str = "cuda:0",
        fp16: bool = True,
        workspace_gb: float = 1.0,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("TensorRTBackend requires a CUDA-capable GPU and CUDA PyTorch.")
        try:
            import tensorrt as trt
        except ImportError as exc:
            raise ImportError(
                "tensorrt is required for TensorRTBackend. Install with: pip install tensorrt"
            ) from exc
        self._trt = trt
        self.device = device
        self.fp16 = bool(fp16)
        self.workspace_bytes = int(workspace_gb * (1 << 30))

    def benchmark_onnx(
        self,
        onnx_path: str | Path,
        input_shape: tuple[int, ...],
        warmup: int = 30,
        runs: int = 100,
    ) -> TimingResult:
        trt = self._trt
        logger = trt.Logger(trt.Logger.ERROR)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, logger)

        with Path(onnx_path).open("rb") as f:
            if not parser.parse(f.read()):
                errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
                raise RuntimeError(f"TensorRT ONNX parse failed: {errors}")

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, self.workspace_bytes)
        if self.fp16 and builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)

        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError(f"TensorRT failed to build engine for {onnx_path}")

        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(serialized)
        context = engine.create_execution_context()

        # Allocate PyTorch CUDA buffers for all engine I/O tensors (TRT 10+ API).
        dev = torch.device(self.device)
        buffers: dict[str, torch.Tensor] = {}
        for i in range(engine.num_io_tensors):
            tname = engine.get_tensor_name(i)
            shape = tuple(engine.get_tensor_shape(tname))
            dtype_trt = engine.get_tensor_dtype(tname)
            dtype_pt = torch.float16 if dtype_trt == trt.DataType.HALF else torch.float32
            buf = torch.randn(shape, device=dev, dtype=dtype_pt)
            buffers[tname] = buf
            context.set_tensor_address(tname, int(buf.data_ptr()))

        stream = torch.cuda.current_stream(dev)
        for _ in range(warmup):
            context.execute_async_v3(stream_handle=int(stream.cuda_stream))
        torch.cuda.synchronize(dev)

        times_ms: list[float] = []
        for _ in range(runs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            context.execute_async_v3(stream_handle=int(stream.cuda_stream))
            end.record(stream)
            end.synchronize()
            times_ms.append(float(start.elapsed_time(end)))

        prec = "fp16" if self.fp16 else "fp32"
        return _summarize_times(times_ms, warmup=warmup, runtime=f"{self.name}_{prec}", device=self.device)


def get_backend(
    runtime: str,
    device: str | None = None,
    threads: int | None = None,
    fp16: bool = True,
) -> RuntimeBackend:
    """Instantiate a RuntimeBackend by name ('onnxruntime', 'openvino', 'tensorrt')."""
    rt = runtime.lower().strip()
    if rt in {"onnxruntime", "ort", "onnx"}:
        return ONNXRuntimeBackend(device=device or "cpu", intra_op_threads=threads)
    if rt in {"openvino", "ov"}:
        return OpenVINOBackend(device=device or "CPU", num_threads=threads)
    if rt in {"tensorrt", "trt"}:
        return TensorRTBackend(device=device or "cuda:0", fp16=fp16)
    raise ValueError(f"Unknown runtime '{runtime}'. Choose from: onnxruntime, openvino, tensorrt.")


def extract_conv_specs(
    model: nn.Module,
    imgsz: int = 640,
    batch: int = 1,
) -> list[ConvSpec]:
    """Trace one forward pass and extract ConvSpec for every Conv2d in `model`."""
    det_model = unwrap_detection_model(model).eval()
    device = next(det_model.parameters()).device
    dtype = next(det_model.parameters()).dtype
    name_to_mod = dict(det_model.named_modules())

    shapes: dict[str, tuple[int, int]] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(layer_name: str):
        def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
            if layer_name not in shapes and inp and isinstance(inp[0], torch.Tensor) and inp[0].ndim == 4:
                shapes[layer_name] = (int(inp[0].shape[2]), int(inp[0].shape[3]))
        return _hook

    conv_names: list[str] = []
    for name, mod in det_model.named_modules():
        if isinstance(mod, nn.Conv2d):
            conv_names.append(name)
            handles.append(mod.register_forward_hook(_make_hook(name)))

    try:
        x = torch.zeros(batch, 3, imgsz, imgsz, device=device, dtype=dtype)
        with torch.no_grad():
            det_model(x)
    finally:
        for h in handles:
            h.remove()

    specs: list[ConvSpec] = []
    for name in conv_names:
        if name not in shapes:
            continue
        conv = name_to_mod[name]
        assert isinstance(conv, nn.Conv2d)
        parent_name, _, leaf = name.rpartition(".")
        parent = name_to_mod.get(parent_name) if leaf == "conv" else None
        has_bn = isinstance(getattr(parent, "bn", None), nn.BatchNorm2d)
        has_act = isinstance(getattr(parent, "act", None), nn.SiLU)
        in_h, in_w = shapes[name]
        specs.append(
            ConvSpec(
                name=name,
                in_channels=int(conv.in_channels),
                out_channels=int(conv.out_channels),
                kernel_size=(int(conv.kernel_size[0]), int(conv.kernel_size[1])),
                stride=(int(conv.stride[0]), int(conv.stride[1])),
                padding=(int(conv.padding[0]), int(conv.padding[1])),
                groups=int(conv.groups),
                dilation=(int(conv.dilation[0]), int(conv.dilation[1])),
                input_h=in_h,
                input_w=in_w,
                has_bn=has_bn,
                has_act=has_act,
            )
        )
    return specs


def select_representative_convs(specs: Sequence[ConvSpec], max_layers: int = 4) -> list[ConvSpec]:
    """Select diverse representative conv blocks across kernels (3x3, 1x1) and resolutions.

    Excludes stem/input layers (in_channels <= 3) and non-unit groups so the step sweep
    reflects internal prunable YOLO backbone/neck convolutions.
    """
    candidates = [s for s in specs if s.in_channels >= 16 and s.out_channels >= 16 and s.groups == 1]
    if not candidates:
        return list(specs[:max_layers])

    selected: list[ConvSpec] = []
    seen_keys: set[tuple[tuple[int, int], tuple[int, int], int]] = set()

    # Prefer distinct (kernel_size, stride, spatial_resolution) buckets across high/mid/low res
    # Sort by spatial area descending, preferring 3x3 first then 1x1
    by_kernel_and_res = sorted(
        candidates,
        key=lambda s: (0 if s.kernel_size == (3, 3) else 1, -(s.input_h * s.input_w), s.in_channels),
    )

    # First pass: pick up to 3 distinct 3x3 resolutions (e.g., 80x80, 40x40, 20x20)
    for s in by_kernel_and_res:
        if s.kernel_size != (3, 3) or s.stride != (1, 1):
            continue
        key = (s.kernel_size, s.stride, s.input_h)
        if key not in seen_keys:
            seen_keys.add(key)
            selected.append(s)
            if len(selected) >= max(1, max_layers - 1):
                break

    # Second pass: add 1x1 conv(s) at distinct resolutions until max_layers reached
    for s in by_kernel_and_res:
        if len(selected) >= max_layers:
            break
        if s.kernel_size != (1, 1):
            continue
        key = (s.kernel_size, s.stride, s.input_h)
        if key not in seen_keys:
            seen_keys.add(key)
            selected.append(s)

    # Fallback: fill remaining slots with any unseen candidates
    for s in candidates:
        if len(selected) >= max_layers:
            break
        if s not in selected:
            selected.append(s)

    return selected[:max_layers]
