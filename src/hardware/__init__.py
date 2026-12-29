"""Hardware export, runtime benchmarking, and latency step profiling (Person A).

Supports ONNX Runtime (CPU/CUDA), OpenVINO (CPU), and TensorRT (GPU FP16)
through a unified per-convolution and full-model benchmarking interface.
"""

from .runtime import (
    ConvSpec,
    ONNXRuntimeBackend,
    OpenVINOBackend,
    RuntimeBackend,
    TensorRTBackend,
    TimingResult,
    build_conv_block,
    export_module_to_onnx,
    extract_conv_specs,
    get_backend,
    get_hardware_info,
    select_representative_convs,
)
from .lut_profiler import (
    build_channel_grid,
    profile_per_conv_lut,
    validate_lut_against_network,
)
from .steps import (
    detect_latency_steps,
    plot_step_curves,
    save_step_sweep,
    sweep_conv_channels,
)

__all__ = [
    "ConvSpec",
    "TimingResult",
    "RuntimeBackend",
    "ONNXRuntimeBackend",
    "OpenVINOBackend",
    "TensorRTBackend",
    "get_backend",
    "get_hardware_info",
    "build_conv_block",
    "export_module_to_onnx",
    "extract_conv_specs",
    "select_representative_convs",
    "build_channel_grid",
    "profile_per_conv_lut",
    "validate_lut_against_network",
    "sweep_conv_channels",
    "detect_latency_steps",
    "save_step_sweep",
    "plot_step_curves",
]
