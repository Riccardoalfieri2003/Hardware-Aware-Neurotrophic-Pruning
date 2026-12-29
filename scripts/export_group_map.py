"""Write the DepGraph group map of a dense YOLOv8, shared by the dynamics and the latency table.

Usage: python scripts/export_group_map.py --model yolov8n --classes 20
Only the architecture matters, so no weights are loaded. The class count changes the head:
use the one of the dataset (20 for PASCAL VOC, 10 for VisDrone, 80 for COCO).
"""

import argparse
import sys
from pathlib import Path

import torch
from ultralytics.nn.tasks import DetectionModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import build_depgraph, prepare_model, save_group_map  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="yolov8n", help="yolov8n, yolov8s, ...")
    parser.add_argument("--classes", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()

    model = prepare_model(DetectionModel(f"{args.model}.yaml", nc=args.classes, verbose=False))
    group_map, _ = build_depgraph(model, torch.zeros(1, 3, 64, 64))
    path = save_group_map(group_map, args.out_dir / f"group_map_{args.model}_nc{args.classes}.json")
    print(f"{path}: {group_map.summary()}")


if __name__ == "__main__":
    main()
