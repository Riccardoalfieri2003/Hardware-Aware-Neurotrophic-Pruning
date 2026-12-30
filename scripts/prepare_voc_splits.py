"""Phase 0: Download PASCAL VOC via Ultralytics and generate strict 3-way splits.

Creates:
  - Portable relative split lists in `configs/splits/` (train_search, control, train_full, val)
  - Ultralytics-ready `./` split lists inside the local VOC root
  - `configs/voc_search.yaml` (Phase 1 ONLY: train_search + held-out control)
  - `configs/voc_final.yaml`  (Phase 2 ONLY: full train 16,551 + official val 4,952)

Examples:
    python scripts/prepare_voc_splits.py
    python scripts/prepare_voc_splits.py --control-size 800 --seed 42
    python scripts/prepare_voc_splits.py --reuse-existing
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.data import prepare_voc_splits


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare deterministic 3-way PASCAL VOC splits.")
    p.add_argument("--voc-root", type=Path, default=None, help="Existing VOC root (downloads via VOC.yaml if omitted).")
    p.add_argument("--control-size", type=int, default=800, help="Number of held-out control images (default: 800, ~5%%).")
    p.add_argument("--seed", type=int, default=42, help="Fixed RNG seed for stratified split (default: 42).")
    p.add_argument("--configs-dir", type=Path, default=ROOT / "configs", help="Output directory for dataset YAMLs.")
    p.add_argument("--splits-dir", type=Path, default=ROOT / "configs" / "splits", help="Output directory for .txt lists.")
    p.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Reuse existing configs/splits/voc_*.txt lists instead of re-sampling.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    summary = prepare_voc_splits(
        voc_root=args.voc_root,
        control_size=args.control_size,
        seed=args.seed,
        configs_dir=args.configs_dir,
        splits_dir=args.splits_dir,
        reuse_existing=args.reuse_existing,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
