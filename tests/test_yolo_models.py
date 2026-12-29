"""Core pipeline on each YOLOv8 size: patch, group map, soft mask, physical pruning.

Run:  pytest tests/                      (yolov8n and yolov8s, CPU)
      pytest tests/ --device cuda        (same on GPU)
"""

import copy

import pytest
import torch
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel

from src.common import (
    ChannelMaskHookManager,
    MockStepLatencyLUT,
    PruningMask,
    apply_physical_pruning,
    build_depgraph,
    compute_model_stats,
    load_group_map,
    load_pruned_checkpoint,
    prepare_model,
    save_group_map,
    save_pruned_checkpoint,
)

from yolo_helpers import load_dense, predict, random_mask


@pytest.fixture(scope="session")
def x(device, imgsz):
    torch.manual_seed(0)
    return torch.rand(2, 3, imgsz, imgsz, device=device)


@pytest.fixture(scope="session")
def dense(model_name, device):
    return load_dense(model_name, device)


@pytest.fixture(scope="session")
def prepared(dense):
    return prepare_model(dense)


@pytest.fixture(scope="session")
def group_map(prepared, x):
    return build_depgraph(copy.deepcopy(prepared), x)[0]


@pytest.fixture(scope="session")
def mask(group_map):
    return random_mask(group_map)


@pytest.fixture(scope="session")
def pruned(prepared, group_map, mask, x):
    return apply_physical_pruning(prepared, group_map, mask, x)


def test_prepare_keeps_outputs_and_input_model(dense, prepared, x):
    assert any(type(m).__name__ == "C2f" for m in dense.modules()), "dense model was modified"
    assert not any(type(m).__name__ == "C2f" for m in prepared.modules())
    torch.testing.assert_close(predict(prepared, x), predict(dense, x), rtol=1e-4, atol=1e-3)


def test_group_map(prepared, group_map, x, tmp_path):
    summary = group_map.summary()
    assert all(summary["by_partition"][p] > 0 for p in ("backbone", "neck", "head"))

    # Every conv is in exactly one group, apart from the protected Detect outputs
    members = [n for g in group_map for n in g.member_names]
    assert len(members) == len(set(members))
    convs = {n for n, m in prepared.named_modules() if isinstance(m, torch.nn.Conv2d)}
    assert convs - set(members) <= set(group_map.ignored_layer_names)

    # Stable ids: a second trace gives the same map, and so does a JSON roundtrip
    again = build_depgraph(copy.deepcopy(prepared), x)[0]
    loaded = load_group_map(save_group_map(group_map, tmp_path / "group_map.json"))
    for other in (again, loaded):
        assert [g.to_dict() for g in other] == [g.to_dict() for g in group_map]


def test_soft_mask_equals_physical_pruning(prepared, group_map, mask, pruned, x):
    """Phase 1 (masks) must score the same network that Phase 2 exports."""
    model = copy.deepcopy(prepared)
    dense_out = predict(model, x)
    with ChannelMaskHookManager(model, group_map, mask):
        masked_out = predict(model, x)
    assert not torch.allclose(masked_out, dense_out), "mask had no effect"
    torch.testing.assert_close(masked_out, predict(pruned, x), rtol=1e-3, atol=1e-2)
    torch.testing.assert_close(predict(model, x), dense_out)  # hooks removed


def test_soft_mask_follows_deepcopy(prepared, group_map, mask, pruned, x):
    """Deep-copied models (e.g., trainer get_model and EMA) must see later mask updates."""
    model = copy.deepcopy(prepared)
    dense_out = predict(model, x)
    with ChannelMaskHookManager(model, group_map) as mgr:
        copied = copy.deepcopy(model)
        mgr.update_all(mask)
        copied_out = predict(copied, x)
    assert not torch.allclose(copied_out, dense_out), "copied model stayed dense"
    torch.testing.assert_close(copied_out, predict(pruned, x), rtol=1e-3, atol=1e-2)


def test_physical_pruning_shrinks_model(prepared, group_map, mask, pruned, x):
    before = compute_model_stats(copy.deepcopy(prepared), x[:1])
    after = compute_model_stats(copy.deepcopy(pruned), x[:1])
    assert after["params"] < before["params"]
    assert after["macs"] < before["macs"]

    modules = dict(pruned.named_modules())
    for g in group_map:
        for name in g.member_names:
            assert modules[name].out_channels == int(mask.masks[g.group_id].sum()), name


def test_group_map_predicts_the_width_of_every_conv(prepared, group_map, mask, pruned, tmp_path):
    """The per-convolution LUT is read at these widths, without building the pruned network."""
    def real(model):
        return {n: (m.in_channels, m.out_channels) for n, m in model.named_modules() if isinstance(m, torch.nn.Conv2d)}

    loaded = load_group_map(save_group_map(group_map, tmp_path / "group_map.json"))
    assert loaded.conv_widths({}) == real(prepared)
    assert loaded.conv_widths(mask.alive_counts()) == real(pruned)
    with pytest.raises(KeyError):
        loaded.conv_widths({"no such group": 1})


@pytest.mark.parametrize("partition", ["backbone", "neck", "head"])
def test_pruning_one_group_at_a_time(prepared, group_map, x, partition):
    """Covers residual, concat and detection-head dependencies separately."""
    for g in [g for g in group_map if g.partition == partition]:
        single = PruningMask.from_prune_indices(group_map, {g.group_id: [0]})
        apply_physical_pruning(prepared, group_map, single, x[:1])


def test_loss_and_gradients_on_pruned_model(pruned, x, device):
    """Needed for Taylor scores and for fine-tuning after pruning."""
    model = copy.deepcopy(pruned).train()
    model.args = get_cfg()
    for name, p in model.named_parameters():
        p.requires_grad_(".dfl." not in name)
    batch = {
        "img": x,
        "batch_idx": torch.tensor([0, 1], device=device),
        "cls": torch.tensor([[0.0], [2.0]], device=device),
        "bboxes": torch.tensor([[0.5, 0.5, 0.4, 0.4], [0.3, 0.3, 0.2, 0.2]], device=device),
    }
    loss, _ = model.loss(batch)
    loss.sum().backward()
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Conv2d) and m.weight.requires_grad:
            assert m.weight.grad is not None and torch.isfinite(m.weight.grad).all(), name


def test_checkpoint_roundtrip(pruned, mask, x, tmp_path, device):
    path = save_pruned_checkpoint(pruned, tmp_path / "pruned.pt", mask)
    model, loaded_mask, _ = load_pruned_checkpoint(path, map_location=device)
    torch.testing.assert_close(predict(model, x), predict(pruned, x))
    assert loaded_mask.alive_counts() == mask.alive_counts()


def test_mock_lut_latency_drops(group_map, mask):
    lut = MockStepLatencyLUT()
    full = {g.group_id: g.num_channels for g in group_map}
    assert lut.estimate_network_latency(mask.alive_counts()) < lut.estimate_network_latency(full)


def test_dataset_with_fewer_classes(model_name, dense, x, device):
    """VOC has 20 classes: the head changes, so the group map must be rebuilt."""
    voc = DetectionModel(f"{model_name}.yaml", nc=20, verbose=False)
    voc.load(dense, verbose=False)
    voc = prepare_model(voc.to(device).eval())
    gm = build_depgraph(voc, x[:1])[0]
    apply_physical_pruning(voc, gm, random_mask(gm), x[:1])
