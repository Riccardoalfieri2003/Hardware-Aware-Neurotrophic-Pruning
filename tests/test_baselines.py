"""Unit tests for Phase 2 engineering baselines (Dense, Taylor, Slimming, FPGM)."""

import copy

import numpy as np
import pytest
import torch
import torch.nn as nn
from ultralytics.nn.tasks import DetectionModel

from src.baselines import (
    bn_l1_regularization_loss,
    dense_baseline_mask,
    fpgm_mask,
    fpgm_scores,
    network_slimming_mask,
    round_channel_count,
    uniform_taylor_mask,
)
from src.common import apply_physical_pruning, build_depgraph, compute_model_stats, prepare_model
from src.common.depgraph import DepGraphGroupMap, GroupInfo


def test_round_channel_count_alignment():
    assert round_channel_count(21, max_channels=32, align_to=8) == 24
    assert round_channel_count(19, max_channels=32, align_to=8) == 16
    assert round_channel_count(2, max_channels=32, align_to=8, min_channels=1) == 8
    assert round_channel_count(19, max_channels=32, align_to=1) == 19


def test_uniform_taylor_prunes_lowest_scores():
    gm = DepGraphGroupMap(
        groups=[
            GroupInfo(
                group_id="g1",
                root_name="g1",
                root_module_type="Conv2d",
                num_channels=8,
                in_channels=8,
                partition="backbone",
                member_names=["g1"],
            )
        ]
    )
    imp = {"g1": np.array([10.0, 1.0, 9.0, 2.0, 8.0, 3.0, 7.0, 4.0])}
    mask = uniform_taylor_mask(gm, imp, prune_ratio=0.5, align_to=1)
    assert mask.masks["g1"].tolist() == [True, False, True, False, True, False, True, False]


def test_fpgm_prunes_filters_closest_to_geometric_median():
    # Three identical filters at 0 (the geometric median) and two distinct outliers at +10, -10.
    conv = nn.Conv2d(1, 5, kernel_size=1, bias=False)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[0].fill_(0.0)
        conv.weight[1].fill_(0.0)
        conv.weight[2].fill_(0.0)
        conv.weight[3].fill_(10.0)
        conv.weight[4].fill_(-10.0)

    class SingleConv(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.c = c

    net = SingleConv(conv)
    gm = DepGraphGroupMap(
        groups=[
            GroupInfo(
                group_id="c",
                root_name="c",
                root_module_type="Conv2d",
                num_channels=5,
                in_channels=1,
                partition="backbone",
                member_names=["c"],
            )
        ]
    )
    scores = fpgm_scores(net, gm)["c"]
    # Outliers 3 and 4 must have strictly higher distinctiveness than the 3 median duplicates
    assert scores[3] > scores[0] and scores[4] > scores[0]
    mask = fpgm_mask(net, gm, prune_ratio=0.6, align_to=1)
    assert mask.masks["c"][3] and mask.masks["c"][4]
    assert int(mask.masks["c"].sum()) == 2


def test_slimming_prunes_smallest_bn_gamma_and_computes_l1():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(4, 4, 1, bias=False)
            self.bn = nn.BatchNorm2d(4)
            with torch.no_grad():
                self.bn.weight.copy_(torch.tensor([0.1, 2.0, 0.2, 3.0]))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.b = Block()

    net = Net()
    gm = DepGraphGroupMap(
        groups=[
            GroupInfo(
                group_id="b.conv",
                root_name="b.conv",
                root_module_type="Conv2d",
                num_channels=4,
                in_channels=4,
                partition="backbone",
                member_names=["b.conv"],
            )
        ]
    )
    l1 = bn_l1_regularization_loss(net, gm)
    assert torch.isclose(l1, torch.tensor(5.3))
    mask = network_slimming_mask(net, gm, prune_ratio=0.5, global_ranking=True, align_to=1)
    assert mask.masks["b.conv"].tolist() == [False, True, False, True]


@pytest.mark.parametrize("align_to", [1, 8])
def test_all_baselines_physically_prune_yolov8n(align_to):
    dense = prepare_model(DetectionModel("yolov8n.yaml", nc=20, verbose=False)).eval()
    x = torch.zeros(1, 3, 64, 64)
    gm, _ = build_depgraph(copy.deepcopy(dense), x)

    assert dense_baseline_mask(gm).total_pruned() == 0

    rng = np.random.default_rng(0)
    fake_taylor = {g.group_id: rng.random(g.num_channels) for g in gm}

    masks = {
        "taylor": uniform_taylor_mask(gm, fake_taylor, prune_ratio=0.25, align_to=align_to),
        "slimming": network_slimming_mask(dense, gm, prune_ratio=0.25, align_to=align_to),
        "fpgm": fpgm_mask(dense, gm, prune_ratio=0.25, align_to=align_to),
    }

    dense_stats = compute_model_stats(copy.deepcopy(dense), x)
    for name, mask in masks.items():
        assert mask.total_pruned() > 0, name
        if align_to == 8:
            for g in gm:
                if g.num_channels >= 8:
                    assert int(mask.masks[g.group_id].sum()) % 8 == 0, f"{name}:{g.group_id}"
        pruned = apply_physical_pruning(dense, gm, mask, x)
        pruned_stats = compute_model_stats(pruned, x)
        assert pruned_stats["params"] < dense_stats["params"], name
