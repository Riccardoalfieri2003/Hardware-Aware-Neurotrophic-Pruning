"""Signal measurement on a tiny network whose exact answers are known."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.common import DepGraphGroupMap, GroupInfo
from src.dynamics import SignalCollector, trophic_support


class Block(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Residual(nn.Module):
    """`a` and `b` are added, so they form one group. The loss is linear in both."""

    def __init__(self):
        super().__init__()
        self.a, self.b = Block(3, 4), Block(3, 4)
        self.keep = torch.ones(4)

    def forward(self, x):
        k = self.keep.view(1, -1, 1, 1)
        self.out_a, self.out_b = self.a(x) * k, self.b(x) * k
        return self.out_a + self.out_b


GROUPS = DepGraphGroupMap(
    groups=[GroupInfo("a.conv", "a.conv", "Conv2d", 4, 3, "backbone", member_names=["a.conv", "b.conv"])]
)


@pytest.fixture
def net():
    torch.manual_seed(0)
    return Residual().eval()


@pytest.fixture
def weights():
    return torch.randn(4, 8, 8, generator=torch.Generator().manual_seed(1))


def images(n, seed=2):
    return torch.randn(n, 3, 8, 8, generator=torch.Generator().manual_seed(seed))


def per_image_loss(net, x, weights):
    return (net(x) * weights).flatten(1).sum(1)


def test_importance_is_the_damage_of_removing_the_whole_group(net, weights):
    """With a linear loss the first-order Taylor estimate is exact."""
    x = images(5)
    with SignalCollector(net, GROUPS) as c:
        per_image_loss(net, x, weights).sum().backward()
        importance = c.pop()["a.conv"].importance
    with torch.no_grad():
        dense = per_image_loss(net, x, weights)
        for ch in range(4):
            net.keep = torch.ones(4)
            net.keep[ch] = 0
            damage = (per_image_loss(net, x, weights) - dense).abs().mean()
            assert importance[ch] == pytest.approx(damage.item(), rel=1e-4)


def test_correlation_pools_the_centred_activations_of_all_members(net, weights):
    x = images(5)
    with SignalCollector(net, GROUPS) as c:
        per_image_loss(net, x, weights).sum().backward()
        corr = c.pop()["a.conv"].correlation
    flat = [o.detach().transpose(0, 1).flatten(1).double().numpy() for o in (net.out_a, net.out_b)]
    stacked = np.concatenate([f - f.mean(1, keepdims=True) for f in flat], axis=1)
    np.testing.assert_allclose(corr, np.corrcoef(stacked), atol=1e-5)


def test_batches_accumulate_and_pop_starts_over(net, weights):
    x = images(6)
    with SignalCollector(net, GROUPS) as c:
        per_image_loss(net, x, weights).sum().backward()
        whole = c.pop()["a.conv"]
        for part in (x[:2], x[2:]):
            per_image_loss(net, part, weights).sum().backward()
        parts = c.pop()["a.conv"]
    np.testing.assert_allclose(parts.importance, whole.importance, rtol=1e-5)
    np.testing.assert_allclose(parts.correlation, whole.correlation, atol=1e-5)


def test_only_backward_passes_count_and_hooks_are_removed(net, weights):
    c = SignalCollector(net, GROUPS)
    with torch.no_grad():
        net(images(2))
    with pytest.raises(RuntimeError):
        c.pop()
    c.remove()
    per_image_loss(net, images(2), weights).sum().backward()
    with pytest.raises(RuntimeError):
        c.pop()


def test_silent_channel_has_no_overlap(net, weights):
    with torch.no_grad():
        for block in (net.a, net.b):
            block.conv.weight[1] = 0
    with SignalCollector(net, GROUPS) as c:
        per_image_loss(net, images(3), weights).sum().backward()
        corr = c.pop()["a.conv"].correlation
    assert np.isnan(corr[1]).all() and np.isfinite(corr[0, [0, 2, 3]]).all()


def test_support_is_relative_to_the_geometric_mean():
    support = trophic_support({"weak": np.array([1.0, 1.0]), "strong": np.array([50.0, 150.0])})
    assert support == pytest.approx({"weak": 0.1, "strong": 10.0})
    with pytest.raises(ValueError):
        trophic_support({"a": np.zeros(2), "b": np.ones(2)})
