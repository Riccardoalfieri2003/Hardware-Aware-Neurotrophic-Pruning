"""Verification tests for Phase 0 deterministic 3-way PASCAL VOC splits."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.common.data import (
    VOC_NAMES,
    VOC_TRAIN_SUBDIRS,
    VOC_VAL_SUBDIRS,
    prepare_voc_splits,
    stratified_train_control_split,
    verify_disjoint_splits,
)


def _build_synthetic_voc(root: Path, n_train: int = 200, n_val: int = 40) -> Path:
    """Create a minimal VOC-structured directory with 20 classes across train and test2007."""
    for idx in range(n_train):
        sub = VOC_TRAIN_SUBDIRS[idx % len(VOC_TRAIN_SUBDIRS)]
        img = root / sub / f"img_{idx:05d}.jpg"
        lbl = root / sub.replace("images/", "labels/", 1) / f"img_{idx:05d}.txt"
        img.parent.mkdir(parents=True, exist_ok=True)
        lbl.parent.mkdir(parents=True, exist_ok=True)
        img.write_bytes(b"")
        cls_id = idx % 20
        lbl.write_text(f"{cls_id} 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    for idx in range(n_val):
        sub = VOC_VAL_SUBDIRS[0]
        img = root / sub / f"val_{idx:05d}.jpg"
        lbl = root / sub.replace("images/", "labels/", 1) / f"val_{idx:05d}.txt"
        img.parent.mkdir(parents=True, exist_ok=True)
        lbl.parent.mkdir(parents=True, exist_ok=True)
        img.write_bytes(b"")
        cls_id = idx % 20
        lbl.write_text(f"{cls_id} 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    return root


def test_stratified_split_is_deterministic_and_balanced():
    keys = [f"images/train2012/{i:05d}.jpg" for i in range(200)]
    labels = [i % 20 for i in range(200)]

    tr1, ct1 = stratified_train_control_split(keys, labels, control_size=40, seed=42)
    tr2, ct2 = stratified_train_control_split(keys, labels, control_size=40, seed=42)

    assert tr1 == tr2 and ct1 == ct2
    assert len(ct1) == 40 and len(tr1) == 160
    assert set(tr1).isdisjoint(ct1)

    # Every one of the 20 classes (10 images each) should contribute exactly 2 images to control
    key_to_cls = dict(zip(keys, labels))
    ctrl_counts = [sum(1 for k in ct1 if key_to_cls[k] == c) for c in range(20)]
    assert ctrl_counts == [2] * 20


def test_verify_disjoint_splits_catches_leakage():
    counts = verify_disjoint_splits(["a.jpg", "b.jpg"], ["c.jpg"], ["d.jpg"])
    assert counts == {"train_search": 2, "control": 1, "val": 1}

    with pytest.raises(ValueError, match="overlapping"):
        verify_disjoint_splits(["a.jpg", "c.jpg"], ["c.jpg"], ["d.jpg"])
    with pytest.raises(ValueError, match="overlapping"):
        verify_disjoint_splits(["a.jpg"], ["c.jpg"], ["c.jpg"])
    with pytest.raises(ValueError, match="overlapping"):
        verify_disjoint_splits(["a.jpg"], ["c.jpg"], ["a.jpg"])
    with pytest.raises(ValueError, match="duplicate"):
        verify_disjoint_splits(["a.jpg", "a.jpg"], ["c.jpg"], ["d.jpg"])
    with pytest.raises(ValueError, match="empty"):
        verify_disjoint_splits([], ["c.jpg"], ["d.jpg"])


def test_prepare_voc_splits_zero_overlap_and_valid_yamls(tmp_path):
    voc_root = _build_synthetic_voc(tmp_path / "VOC", n_train=200, n_val=40)
    configs_dir = tmp_path / "configs"
    splits_dir = configs_dir / "splits"

    summary = prepare_voc_splits(
        voc_root=voc_root,
        control_size=20,
        seed=42,
        configs_dir=configs_dir,
        splits_dir=splits_dir,
    )
    assert summary["counts"] == {
        "train_search": 180,
        "control": 20,
        "val": 40,
        "train_full": 200,
    }

    # Check portable split files have strictly zero overlap
    tr_s = (splits_dir / "voc_train_search.txt").read_text(encoding="utf-8").splitlines()
    ctrl = (splits_dir / "voc_control.txt").read_text(encoding="utf-8").splitlines()
    tr_f = (splits_dir / "voc_train_full.txt").read_text(encoding="utf-8").splitlines()
    val = (splits_dir / "voc_val.txt").read_text(encoding="utf-8").splitlines()

    verify_disjoint_splits(tr_s, ctrl, val)
    assert set(tr_s) | set(ctrl) == set(tr_f)

    # Verify generated Ultralytics YAMLs
    search_text = (configs_dir / "voc_search.yaml").read_text(encoding="utf-8")
    final_text = (configs_dir / "voc_final.yaml").read_text(encoding="utf-8")

    assert "train: train_search.txt" in search_text
    assert "val: control.txt" in search_text
    assert "val.txt" not in search_text
    assert "train: train_full.txt" in final_text
    assert "val: val.txt" in final_text
    for idx, cls_name in VOC_NAMES.items():
        assert f"  {idx}: {cls_name}" in search_text
        assert f"  {idx}: {cls_name}" in final_text

    # Verify every path in the Ultralytics `./` split files actually resolves on disk
    for fname, expected_n in [
        ("train_search.txt", 180),
        ("control.txt", 20),
        ("train_full.txt", 200),
        ("val.txt", 40),
    ]:
        lines = (voc_root / fname).read_text(encoding="utf-8").splitlines()
        assert len(lines) == expected_n
        assert all((voc_root / line.removeprefix("./")).exists() for line in lines)

    # Verify --reuse-existing reproduces identical splits
    summary_reused = prepare_voc_splits(
        voc_root=voc_root,
        control_size=99,  # ignored when reuse_existing=True
        seed=999,
        configs_dir=configs_dir,
        splits_dir=splits_dir,
        reuse_existing=True,
    )
    assert summary_reused["counts"] == summary["counts"]
    assert (splits_dir / "voc_control.txt").read_text(encoding="utf-8").splitlines() == ctrl
