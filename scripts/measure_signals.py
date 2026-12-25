"""Measure Taylor importance and channel correlations of a dense YOLOv8 on labelled images.

Usage: python scripts/measure_signals.py --weights weights/yolov8n.pt --images datasets/coco128/images/train2017
Writes an .npz with the signals of all images and of two random halves (to judge the noise).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_yolo_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import build_depgraph, prepare_model, save_group_map  # noqa: E402
from src.dynamics import SignalCollector  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", required=True)
    parser.add_argument("--images", required=True, help="folder .../images/<split>, with labels in .../labels/<split>")
    parser.add_argument("--out", default="runs/signals")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    yolo = YOLO(args.weights)
    model = prepare_model(yolo.model).to(args.device)
    group_map, _ = build_depgraph(model, torch.rand(1, 3, args.imgsz, args.imgsz, device=args.device))
    # Detect must be in train mode to return what the loss needs; BatchNorm stays frozen
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()
    model.args = get_cfg(overrides={"imgsz": args.imgsz})

    data = {"names": yolo.names, "nc": len(yolo.names), "channels": 3}
    dataset = build_yolo_dataset(model.args, args.images, args.batch, data, mode="val")
    order = np.random.default_rng(args.seed).permutation(len(dataset))
    halves = np.array_split(order, 2)

    out = {}
    with SignalCollector(model, group_map) as collector:
        for name, indices in (("all", order), ("half0", halves[0]), ("half1", halves[1])):
            for start in range(0, len(indices), args.batch):
                batch = dataset.collate_fn([dataset[int(i)] for i in indices[start : start + args.batch]])
                batch = {k: v.to(args.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                batch["img"] = batch["img"].float() / 255
                model.zero_grad(set_to_none=True)
                model.loss(batch)[0].sum().backward()
            for gid, s in collector.pop().items():
                out[f"{name}/importance/{gid}"] = s.importance
                out[f"{name}/correlation/{gid}"] = s.correlation.astype(np.float32)

    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    stem = Path(args.weights).stem
    np.savez_compressed(folder / f"{stem}.npz", **out)
    save_group_map(group_map, folder / f"{stem}_groups.json")
    print(f"{len(dataset)} images, {len(group_map)} groups -> {folder / stem}.npz")


if __name__ == "__main__":
    main()
