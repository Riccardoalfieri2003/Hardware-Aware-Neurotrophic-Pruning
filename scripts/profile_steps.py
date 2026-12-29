"""Phase 1 / Gate 1: Sweep channel widths on representative YOLO layers to detect latency steps.

Examples:
    python scripts/profile_steps.py --model yolov8n --runtime onnxruntime --device cpu
    python scripts/profile_steps.py --model yolov8n --runtime openvino --device CPU
    python scripts/profile_steps.py --model yolov8n --runtime tensorrt --device cuda --fp16
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO

from src.common.depgraph import prepare_model
from src.hardware import (
    detect_latency_steps,
    extract_conv_specs,
    get_backend,
    get_hardware_info,
    plot_step_curves,
    save_step_sweep,
    select_representative_convs,
    sweep_conv_channels,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Profile per-convolution channel latency steps (Gate 1).")
    p.add_argument("--model", default="yolov8n", help="YOLO model name or .pt path (e.g. yolov8n, yolov8s).")
    p.add_argument(
        "--runtime",
        default="onnxruntime",
        choices=["onnxruntime", "openvino", "tensorrt"],
        help="Target inference runtime.",
    )
    p.add_argument("--device", default=None, help="Target device (e.g. cpu, CPU, cuda:0).")
    p.add_argument("--fp16", action="store_true", help="Enable FP16 (TensorRT backend).")
    p.add_argument("--imgsz", type=int, default=640, help="Input image size (default: 640).")
    p.add_argument("--batch", type=int, default=1, help="Batch size (default: 1).")
    p.add_argument("--min-ch", type=int, default=1, help="Minimum channel width to sweep.")
    p.add_argument("--max-ch", type=int, default=128, help="Maximum channel width to sweep.")
    p.add_argument("--step", type=int, default=1, help="Channel sweep increment (default: 1).")
    p.add_argument(
        "--vary",
        default="out",
        choices=["out", "in", "both"],
        help="Which channel dimension(s) to vary (default: out).",
    )
    p.add_argument("--layers", type=int, default=3, help="Number of representative layers to profile.")
    p.add_argument("--warmup", type=int, default=15, help="Warmup runs per width.")
    p.add_argument("--runs", type=int, default=40, help="Timed runs per width (median reported).")
    p.add_argument("--rounds", type=int, default=3, help="Repeated measurement rounds (default: 3).")
    p.add_argument("--no-randomize", action="store_true", help="Disable randomized width order per round.")
    p.add_argument("--threads", type=int, default=None, help="CPU thread count for ORT/OpenVINO.")
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: artifacts/step_profile_...).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()

    model_stem = Path(args.model).stem
    out_dir = args.out_dir or (ROOT / "artifacts" / f"step_profile_{model_stem}_{args.runtime}")

    print(f"[Gate 1] Loading {args.model} (imgsz={args.imgsz}, batch={args.batch}) ...")
    model_path = args.model if args.model.endswith(".pt") else f"{args.model}.pt"
    prepared = prepare_model(YOLO(model_path).model)
    all_specs = extract_conv_specs(prepared, imgsz=args.imgsz, batch=args.batch)
    selected = select_representative_convs(all_specs, max_layers=args.layers)

    backend = get_backend(
        runtime=args.runtime,
        device=args.device,
        threads=args.threads,
        fp16=args.fp16,
    )
    widths = list(range(args.min_ch, args.max_ch + 1, args.step))

    print(
        f"[Gate 1] Runtime={backend.name} ({backend.device}) | "
        f"Sweeping {len(widths)} widths ({args.min_ch}..{args.max_ch}, step={args.step}, vary={args.vary}) "
        f"across {len(selected)} layers:"
    )
    for s in selected:
        print(
            f"  - {s.name}: in={s.in_channels}, out={s.out_channels}, "
            f"k={s.kernel_size}, stride={s.stride}, HxW={s.input_h}x{s.input_w}"
        )

    layer_results = []
    for s in selected:
        t_layer = time.perf_counter()
        records = sweep_conv_channels(
            spec=s,
            backend=backend,
            widths=widths,
            vary=args.vary,
            batch=args.batch,
            warmup=args.warmup,
            runs=args.runs,
            rounds=args.rounds,
            randomize=not args.no_randomize,
        )
        analysis = detect_latency_steps(
            [r["width"] for r in records],
            [r["median_ms"] for r in records],
        )
        layer_results.append({"spec": s.to_dict(), "records": records, "analysis": analysis})
        elapsed = time.perf_counter() - t_layer
        print(
            f"  Done {s.name} in {elapsed:.1f}s -> "
            f"step={analysis['detected_tile_step']}, "
            f"verdict={analysis['verdict']}, "
            f"contrast={analysis['best_contrast_ratio']:.2f}, "
            f"range=[{analysis['min_ms']:.3f}, {analysis['max_ms']:.3f}] ms"
        )

    metadata = {
        "model": args.model,
        "runtime": backend.name,
        "device": backend.device,
        "fp16": bool(args.fp16),
        "imgsz": args.imgsz,
        "batch": args.batch,
        "vary": args.vary,
        "min_ch": args.min_ch,
        "max_ch": args.max_ch,
        "step": args.step,
        "warmup": args.warmup,
        "runs": args.runs,
        "threads": args.threads,
        "hardware": get_hardware_info(),
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
    }

    json_path, csv_path = save_step_sweep(out_dir, metadata, layer_results)
    png_path = plot_step_curves(
        layer_results,
        out_dir / "step_profile.png",
        title=f"{model_stem} | {backend.name} ({backend.device}) | vary={args.vary}, imgsz={args.imgsz}",
    )

    print(f"\n[Gate 1] Saved JSON: {json_path}")
    print(f"[Gate 1] Saved CSV:  {csv_path}")
    if png_path is not None:
        print(f"[Gate 1] Saved PNG:  {png_path}")
    print(f"[Gate 1] Total time: {metadata['total_elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
