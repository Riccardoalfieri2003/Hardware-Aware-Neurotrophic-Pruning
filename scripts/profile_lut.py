"""Phase 2 (Person A): Profile a per-convolution LUT and validate it against whole-network latency.

Examples:
    # Fast smoke check on YOLOv8n (coarse grid, 160 px):
    python scripts/profile_lut.py --model yolov8n --classes 20 --smoke

    # Full production LUT on the single designated idle CPU (ONNX Runtime, T=8):
    python scripts/profile_lut.py --model yolov8n --classes 20 --imgsz 640 --tile-step 8 --threads 4 --rounds 3 --validate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from ultralytics.nn.tasks import DetectionModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import build_depgraph, load_group_map, prepare_model, save_lut
from src.hardware import get_backend, profile_per_conv_lut, validate_lut_against_network


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Profile a per-convolution hardware latency LUT (Phase 2).")
    p.add_argument("--model", default="yolov8n", help="YOLO architecture (e.g., yolov8n, yolov8s).")
    p.add_argument("--classes", type=int, default=20, help="Dataset class count (20 for PASCAL VOC).")
    p.add_argument("--group-map", type=Path, default=None, help="Existing group_map JSON (auto-detected if omitted).")
    p.add_argument("--runtime", default="onnxruntime", choices=["onnxruntime", "openvino", "tensorrt"])
    p.add_argument("--device", default=None, help="Target device (e.g., cpu, CPU, cuda:0).")
    p.add_argument("--fp16", action="store_true", help="Enable FP16 (TensorRT).")
    p.add_argument("--imgsz", type=int, default=640, help="Input resolution (default: 640).")
    p.add_argument("--batch", type=int, default=1, help="Batch size (default: 1).")
    p.add_argument("--tile-step", type=int, default=8, help="Hardware tile/SIMD step T (default: 8).")
    p.add_argument("--max-aligned-points", type=int, default=8, help="Max aligned grid points per axis.")
    p.add_argument("--no-misaligned", action="store_true", help="Omit misaligned (+1) probes (not recommended on CPU).")
    p.add_argument("--rounds", type=int, default=3, help="Randomized measurement rounds (default: 3).")
    p.add_argument("--warmup", type=int, default=5, help="Warmup runs per conv config.")
    p.add_argument("--runs", type=int, default=12, help="Timed runs per conv config.")
    p.add_argument("--stat", default="p10", choices=["p10", "median", "mean"], help="Statistic per round (default: p10).")
    p.add_argument("--threads", type=int, default=4, help="CPU thread count (default: 4).")
    p.add_argument("--validate", action="store_true", help="Validate LUT against real full-network timings.")
    p.add_argument("--val-rounds", type=int, default=5, help="Rounds for whole-network validation.")
    p.add_argument("--smoke", action="store_true", help="Fast smoke preset (imgsz=160, coarse grid, 1 round, validate).")
    p.add_argument("--out", type=Path, default=None, help="Output LUT JSON path.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.imgsz = 160
        args.max_aligned_points = 2
        args.rounds = 1
        args.warmup = 2
        args.runs = 4
        args.val_rounds = 2
        args.validate = True

    model = prepare_model(DetectionModel(f"{args.model}.yaml", nc=args.classes, verbose=False)).eval()

    default_gm = ROOT / "artifacts" / f"group_map_{args.model}_nc{args.classes}.json"
    if args.group_map is not None:
        group_map = load_group_map(args.group_map)
    elif default_gm.exists():
        group_map = load_group_map(default_gm)
    else:
        group_map, _ = build_depgraph(model, torch.zeros(1, 3, 64, 64))

    backend = get_backend(args.runtime, device=args.device, threads=args.threads, fp16=args.fp16)

    def _progress(done: int, total: int, msg: str) -> None:
        print(f"  [LUT] {done}/{total} ({100.0 * done / total:5.1f}%) — {msg}", flush=True)

    print(
        f"[Phase 2] Profiling per-conv LUT: model={args.model} (nc={args.classes}), "
        f"runtime={backend.name} ({backend.device}), imgsz={args.imgsz}, T={args.tile_step}, "
        f"misaligned={not args.no_misaligned}, rounds={args.rounds}"
    )
    lut = profile_per_conv_lut(
        model=model,
        group_map=group_map,
        backend=backend,
        imgsz=args.imgsz,
        batch=args.batch,
        tile_step=args.tile_step,
        include_misaligned=not args.no_misaligned,
        max_aligned_points=args.max_aligned_points,
        rounds=args.rounds,
        warmup=args.warmup,
        runs=args.runs,
        stat=args.stat,
        progress_cb=_progress,
    )

    if args.out is not None:
        out_path = args.out
    elif args.smoke:
        out_path = ROOT / "artifacts" / f"lut_{args.model}_{args.runtime}_smoke.json"
    else:
        out_path = ROOT / "artifacts" / f"lut_{args.model}_nc{args.classes}_{args.runtime}.json"

    save_lut(lut, out_path)
    print(f"[Phase 2] Saved LUT ({lut.metadata['total_convs']} convs, "
          f"{lut.metadata['unique_conv_configs']} unique configs) to {out_path}")

    if args.validate:
        print("[Phase 2] Validating LUT against real physically-pruned networks ...")
        report = validate_lut_against_network(
            model=model,
            group_map=group_map,
            lut=lut,
            backend=backend,
            imgsz=args.imgsz,
            batch=args.batch,
            rounds=args.val_rounds,
            warmup=args.warmup,
            runs=args.runs,
        )
        val_path = out_path.with_suffix(".validation.json")
        val_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"[Phase 2] Validation: Pearson r={report['pearson_r']:.3f}, "
            f"Spearman rho={report['spearman_rho']:.3f}, MAPE={100 * report['mape']:.1f}%"
        )
        for c in report["cases"]:
            print(
                f"  - {c['name']:20s}: LUT={c['lut_ms']:6.2f} ms | "
                f"Real={c['real_ms']:6.2f} ms | ratio={c['ratio_real_over_lut']:.2f}x"
            )
        print(f"[Phase 2] Saved validation report to {val_path}")


if __name__ == "__main__":
    main()
