"""Is a pruned YOLOv8 faster when its widths are multiples of 8? Whole-network CPU latency.

Needs `src/hardware/` (branch `Riccardo`) and onnxruntime.
Usage: python scripts/measure_alignment.py
Only the widths matter for latency, so the networks have random weights. Every round measures
all networks in random order, and networks are compared within the same round: the computer
slows down and speeds up over time, which would spoil a comparison between distant moments.
"""

import argparse
import copy
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from ultralytics.nn.tasks import DetectionModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import PruningMask, apply_physical_pruning, build_depgraph, prepare_model  # noqa: E402
from src.hardware import export_module_to_onnx, get_backend  # noqa: E402


def three_quarters(n: int) -> int:
    return math.ceil(0.75 * n / 8) * 8


NETWORKS = {  # name -> channels kept by a group of n
    "dense": lambda n: n,
    "every group -1": lambda n: n - 1,
    "every group -4": lambda n: n - 4,
    "every group -8": lambda n: n - 8,
    "3/4, multiple of 8": three_quarters,
    "3/4, multiple of 8, +1": lambda n: min(n, three_quarters(n) + 1),
    "3/4, multiple of 8, -1": lambda n: three_quarters(n) - 1,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="yolov8n")
    parser.add_argument("--classes", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=14)
    args = parser.parse_args()

    backend = get_backend("onnxruntime", threads=args.threads)
    rng = np.random.default_rng(0)
    dense = prepare_model(DetectionModel(f"{args.model}.yaml", nc=args.classes, verbose=False)).eval()
    small, x = torch.zeros(1, 3, 64, 64), torch.zeros(1, 3, args.imgsz, args.imgsz)
    group_map, _ = build_depgraph(copy.deepcopy(dense), small)

    with tempfile.TemporaryDirectory() as tmp:
        paths, params = {}, {}
        for i, (name, keep) in enumerate(NETWORKS.items()):
            mask = PruningMask.all_alive(group_map)
            for g in group_map:
                mask.masks[g.group_id][keep(g.num_channels):] = False
            net = apply_physical_pruning(copy.deepcopy(dense), group_map, mask, small).eval()
            net.model[-1].export, net.model[-1].format = True, "onnx"
            paths[name] = export_module_to_onnx(net, x, Path(tmp) / f"{i}.onnx")
            params[name] = sum(p.numel() for p in net.parameters()) / 1e6
        times = {name: [] for name in NETWORKS}
        for _ in range(args.rounds):
            for name in rng.permutation(list(NETWORKS)):
                times[name].append(backend.benchmark_onnx(paths[name], tuple(x.shape), warmup=3, runs=8).p10_ms)

    base, aligned = np.array(times["dense"]), np.array(times["3/4, multiple of 8"])
    print(f"{'network':24s} params  best ms  vs dense  vs aligned 3/4  (medians of within-round ratios)")
    for name, t in times.items():
        t = np.array(t)
        print(f"{name:24s} {params[name]:5.2f}M  {t.min():6.1f}  {np.median(t / base):8.2f}  {np.median(t / aligned):14.2f}")


if __name__ == "__main__":
    main()
