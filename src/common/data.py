"""Dataset utilities and deterministic 3-way split management (Phase 0).

Implements strict validation isolation for PASCAL VOC 2007+2012 (`VOC.yaml`):
  - `train_search`: training images used during Phase 1 (evolution, dynamics, HP search)
  - `control`:      fixed held-out subset (~800 images, 5% of train, stratified by primary
                    class, seed=42) carved out of the training set for Phase 1 fitness mAP
  - `val`:          official VOC 2007 test/val split (4,952 images), strictly untouched
                    until Phase 2 final benchmarking

Portable relative image keys (POSIX paths relative to VOC root) are saved under
`configs/splits/`, while machine-local Ultralytics `.txt` lists (with `./images/...`
entries) are materialized inside the VOC dataset root alongside `configs/voc_search.yaml`
and `configs/voc_final.yaml`.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

VOC_NAMES: dict[int, str] = {
    0: "aeroplane",
    1: "bicycle",
    2: "bird",
    3: "boat",
    4: "bottle",
    5: "bus",
    6: "car",
    7: "cat",
    8: "chair",
    9: "cow",
    10: "diningtable",
    11: "dog",
    12: "horse",
    13: "motorbike",
    14: "person",
    15: "pottedplant",
    16: "sheep",
    17: "sofa",
    18: "train",
    19: "tvmonitor",
}

VOC_TRAIN_SUBDIRS: tuple[str, ...] = (
    "images/train2012",
    "images/train2007",
    "images/val2012",
    "images/val2007",
)
VOC_VAL_SUBDIRS: tuple[str, ...] = ("images/test2007",)

IMAGE_SUFFIXES: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


def collect_relative_images(voc_root: Path, subdirs: Sequence[str]) -> list[str]:
    """Collect sorted POSIX image paths relative to `voc_root` from `subdirs`."""
    found: list[str] = []
    for sub in subdirs:
        d = voc_root / sub
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
                found.append(p.relative_to(voc_root).as_posix())
    return sorted(set(found))


def primary_class_for_image(image_rel: str, voc_root: Path) -> int:
    """Return the primary YOLO class id for `image_rel` (most frequent; ties -> lowest id; -1 if empty)."""
    rel_path = Path(image_rel)
    parts = list(rel_path.parts)
    if parts and parts[0] == "images":
        parts[0] = "labels"
    label_path = voc_root.joinpath(*parts).with_suffix(".txt")
    if not label_path.exists():
        return -1

    counts: Counter[int] = Counter()
    for line in label_path.read_text(encoding="utf-8").splitlines():
        toks = line.strip().split()
        if not toks:
            continue
        try:
            counts[int(float(toks[0]))] += 1
        except ValueError:
            continue
    if not counts:
        return -1
    # Sort by (-count, class_id) for deterministic tie-breaking
    return min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]


def stratified_train_control_split(
    image_keys: Sequence[str],
    labels: Sequence[int],
    control_size: int = 800,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Deterministically carve `control_size` stratified images out of `image_keys`.

    Uses largest-remainder proportional allocation per stratum so `len(control) == control_size`
    exactly while preserving class proportions across strata.
    """
    n = len(image_keys)
    if n != len(labels):
        raise ValueError(f"image_keys ({n}) and labels ({len(labels)}) must have equal length.")
    if not (1 <= control_size < n):
        raise ValueError(f"control_size must be in [1, {n - 1}], got {control_size}.")

    # Group indices by stratum label in deterministic sorted key order
    order = sorted(range(n), key=lambda i: image_keys[i])
    strata: dict[int, list[str]] = {}
    for i in order:
        strata.setdefault(int(labels[i]), []).append(str(image_keys[i]))

    # Proportional allocation via largest-remainder method
    exact = {cls: len(items) * control_size / float(n) for cls, items in strata.items()}
    alloc = {cls: min(len(strata[cls]), int(np.floor(val))) for cls, val in exact.items()}
    remainder = control_size - sum(alloc.values())
    if remainder > 0:
        ranked = sorted(
            strata.keys(),
            key=lambda cls: (-(exact[cls] - alloc[cls]), cls),
        )
        for cls in ranked:
            if remainder == 0:
                break
            if alloc[cls] < len(strata[cls]):
                alloc[cls] += 1
                remainder -= 1

    rng = np.random.default_rng(seed)
    train_search: list[str] = []
    control: list[str] = []
    for cls in sorted(strata.keys()):
        items = list(strata[cls])
        perm = rng.permutation(len(items))
        k = alloc[cls]
        ctrl_idx = set(int(i) for i in perm[:k])
        for idx, key in enumerate(items):
            if idx in ctrl_idx:
                control.append(key)
            else:
                train_search.append(key)

    return sorted(train_search), sorted(control)


def verify_disjoint_splits(
    train_search: Sequence[str],
    control: Sequence[str],
    val: Sequence[str],
) -> dict[str, int]:
    """Assert non-empty splits, no internal duplicates, and strictly zero cross-split overlap."""
    splits = {
        "train_search": list(train_search),
        "control": list(control),
        "val": list(val),
    }
    sets: dict[str, set[str]] = {}
    for name, items in splits.items():
        if len(items) == 0:
            raise ValueError(f"Split '{name}' is empty.")
        s = set(items)
        if len(s) != len(items):
            raise ValueError(f"Split '{name}' contains {len(items) - len(s)} duplicate entries.")
        sets[name] = s

    pairs = [("train_search", "control"), ("train_search", "val"), ("control", "val")]
    for a, b in pairs:
        overlap = sets[a] & sets[b]
        if overlap:
            sample = sorted(overlap)[:5]
            raise ValueError(
                f"Split leakage detected: {len(overlap)} overlapping images between '{a}' and '{b}' "
                f"(sample: {sample})."
            )
    return {name: len(items) for name, items in splits.items()}


def _write_lines(path: Path, lines: Sequence[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_split_lists(
    voc_root: Path,
    splits_dir: Path,
    train_search: Sequence[str],
    control: Sequence[str],
    train_full: Sequence[str],
    val: Sequence[str],
) -> dict[str, Path]:
    """Write portable relative split lists under `splits_dir` and Ultralytics `./` lists in `voc_root`."""
    portable = {
        "voc_train_search": _write_lines(splits_dir / "voc_train_search.txt", train_search),
        "voc_control": _write_lines(splits_dir / "voc_control.txt", control),
        "voc_train_full": _write_lines(splits_dir / "voc_train_full.txt", train_full),
        "voc_val": _write_lines(splits_dir / "voc_val.txt", val),
    }

    # Ultralytics BaseDataset resolves `./...` relative to the .txt file's parent directory (voc_root).
    def _as_dot_rel(items: Sequence[str]) -> list[str]:
        return [f"./{x}" if not x.startswith("./") else x for x in items]

    _write_lines(voc_root / "train_search.txt", _as_dot_rel(train_search))
    _write_lines(voc_root / "control.txt", _as_dot_rel(control))
    _write_lines(voc_root / "train_full.txt", _as_dot_rel(train_full))
    _write_lines(voc_root / "val.txt", _as_dot_rel(val))
    return portable


def _format_voc_yaml(header: str, root_posix: str, train_file: str, val_file: str, names: Mapping[int, str]) -> str:
    lines = [
        header.rstrip("\n"),
        f"path: {root_posix}",
        f"train: {train_file}",
        f"val: {val_file}",
        "names:",
    ]
    for idx in sorted(names):
        lines.append(f"  {int(idx)}: {names[idx]}")
    return "\n".join(lines) + "\n"


def write_voc_yamls(
    voc_root: Path,
    configs_dir: Path,
    names: Mapping[int, str] = VOC_NAMES,
) -> tuple[Path, Path]:
    """Generate `configs/voc_search.yaml` (Phase 1) and `configs/voc_final.yaml` (Phase 2)."""
    configs_dir.mkdir(parents=True, exist_ok=True)
    root_posix = voc_root.resolve().as_posix()

    search_path = configs_dir / "voc_search.yaml"
    final_path = configs_dir / "voc_final.yaml"

    search_header = (
        "# Phase 1 ONLY (evolution, Adaptive BN fitness, baseline HP search).\n"
        "# Uses train_search + held-out control split. Official VOC val is NEVER touched here."
    )
    final_header = (
        "# Phase 2 ONLY (final fine-tuning and official validation benchmarking).\n"
        "# Uses full VOC 2007+2012 train (16,551) + official VOC 2007 val (4,952)."
    )

    search_path.write_text(
        _format_voc_yaml(search_header, root_posix, "train_search.txt", "control.txt", names),
        encoding="utf-8",
    )
    final_path.write_text(
        _format_voc_yaml(final_header, root_posix, "train_full.txt", "val.txt", names),
        encoding="utf-8",
    )
    return search_path, final_path


def ensure_voc_downloaded() -> Path:
    """Ensure PASCAL VOC is downloaded and converted via Ultralytics `check_det_dataset('VOC.yaml')`."""
    from ultralytics.data.utils import check_det_dataset

    info = check_det_dataset("VOC.yaml")
    return Path(info["path"])


def prepare_voc_splits(
    voc_root: str | Path | None = None,
    control_size: int = 800,
    seed: int = 42,
    configs_dir: str | Path = Path("configs"),
    splits_dir: str | Path = Path("configs") / "splits",
    reuse_existing: bool = False,
) -> dict[str, Any]:
    """End-to-end VOC 3-way split preparation and verification."""
    root = Path(voc_root) if voc_root is not None else ensure_voc_downloaded()
    cfg_dir = Path(configs_dir)
    spl_dir = Path(splits_dir)

    existing_ctrl = spl_dir / "voc_control.txt"
    existing_train = spl_dir / "voc_train_search.txt"
    existing_val = spl_dir / "voc_val.txt"

    if reuse_existing and existing_ctrl.exists() and existing_train.exists() and existing_val.exists():
        train_search = _read_lines(existing_train)
        control = _read_lines(existing_ctrl)
        val = _read_lines(existing_val)
        train_full = sorted(set(train_search) | set(control))
    else:
        train_full = collect_relative_images(root, VOC_TRAIN_SUBDIRS)
        val = collect_relative_images(root, VOC_VAL_SUBDIRS)
        if not train_full or not val:
            raise FileNotFoundError(
                f"Expected VOC image folders under {root} ({VOC_TRAIN_SUBDIRS}, {VOC_VAL_SUBDIRS})."
            )
        labels = [primary_class_for_image(rel, root) for rel in train_full]
        train_search, control = stratified_train_control_split(
            train_full, labels, control_size=control_size, seed=seed
        )

    counts = verify_disjoint_splits(train_search, control, val)
    if set(train_search) | set(control) != set(train_full):
        raise ValueError("train_search U control must equal train_full.")

    split_paths = write_split_lists(root, spl_dir, train_search, control, train_full, val)
    search_yaml, final_yaml = write_voc_yamls(root, cfg_dir)

    return {
        "voc_root": str(root.resolve()),
        "seed": int(seed),
        "counts": {**counts, "train_full": len(train_full)},
        "split_files": {k: str(v) for k, v in split_paths.items()},
        "yamls": {"search": str(search_yaml), "final": str(final_yaml)},
    }
