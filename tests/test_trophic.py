"""Trophic dynamics on hand-made layers. No model or download needed."""

import numpy as np
import pytest

from src.common.lut import MockStepLatencyLUT
from src.dynamics import TrophicLayer, TrophicParams

LUT = MockStepLatencyLUT()


def develop(importance, correlation, support=1.0, steps=60, **genes):
    layer = TrophicLayer("x", len(importance), TrophicParams(**genes), LUT, support)
    for _ in range(steps):
        layer.step(importance, correlation)
    return layer


def random_layer(n, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(500, 20)) @ rng.normal(size=(20, n)) + 4 * rng.normal(size=(500, n))
    return rng.lognormal(0, 0.6, n), np.corrcoef(x.T)


def test_channels_without_rivals_settle_at_their_growth_rate():
    layer = develop([0.5, 1.0, 1.5], np.eye(3), kappa=0, d=1.0, steps=200)
    np.testing.assert_allclose(layer.abundance, [0.5, 1.0, 1.5], rtol=1e-6)


def test_of_two_duplicates_only_the_more_useful_survives():
    corr = np.eye(3)
    corr[0, 1] = corr[1, 0] = -0.99  # opposite sign is still the same information
    assert develop([1.0, 1.4, 0.6], corr, kappa=0, d=1.0).alive.tolist() == [False, True, True]


def test_no_competition_without_lambda():
    corr = np.full((3, 3), 0.99)
    assert develop([1.0, 1.4, 0.6], corr, kappa=0, lam=0, d=1.0).alive.all()


def test_death_needs_k_consecutive_updates():
    genes = dict(kappa=0, k=3, theta=0.1, beta=0.0, d=1.0, eta0=1.0)
    layer = TrophicLayer("x", 2, TrophicParams(**genes), LUT)
    layer.abundance[0] = 0.08
    layer.step([0.1, 1.0], np.eye(2))
    layer.step([0.1, 1.0], np.eye(2))
    assert layer.alive.all() and layer.abundance[0] < 0.1
    for _ in range(4):  # the channel becomes useful in time and recovers
        layer.step([5.0, 1.0], np.eye(2))
    assert layer.alive.all() and layer.abundance[0] > 0.1

    layer.abundance[0] = 1e-6
    alive = [layer.step([0.0, 1.0], np.eye(2))[0] for _ in range(3)]
    assert alive == [True, True, False]


def test_dead_channels_stay_dead_and_are_ignored():
    corr = np.eye(3)
    corr[0, 1] = corr[1, 0] = 0.99
    layer = develop([1.0, 1.4, 0.6], corr, kappa=0, d=1.0)
    corr[0, :] = corr[:, 0] = np.nan  # what a masked channel really produces
    for _ in range(50):
        layer.step([np.nan, 1.4, 0.6], corr)
    assert layer.alive.tolist() == [False, True, True]
    np.testing.assert_allclose(layer.abundance, [0, 1.4, 0.6], rtol=1e-3)


@pytest.mark.parametrize("n", [16, 64, 256])
def test_kappa_weighs_the_same_at_any_width(n):
    layer = develop(np.ones(n), np.eye(n), kappa=0.25, d=1.0, steps=200)
    np.testing.assert_allclose(layer.abundance, 0.75, rtol=1e-6)


def test_lone_channel_in_a_tile_dies_unless_very_useful():
    importance = np.linspace(1.1, 0.9, 17)
    assert develop(importance, np.eye(17)).alive.sum() == 16
    importance[-1] = 20.0  # now another channel is the last one in the ranking
    assert develop(importance, np.eye(17)).alive[-1]


def test_beta_does_not_change_the_strength_of_competition():
    importance, corr = random_layer(64)
    alive = [develop(importance, corr, beta=b).alive for b in (0.0, 0.8, 0.99)]
    assert 0 < alive[0].sum() < 64
    assert (alive[0] == alive[1]).all() and (alive[0] == alive[2]).all()


def test_support_protects_a_layer_but_not_its_duplicates():
    importance, corr = random_layer(128)
    corr[0, 1] = corr[1, 0] = 0.99
    importance[:2] = 2.0, 1.4
    weak, normal, strong = (develop(importance, corr, support=s) for s in (0.25, 1.0, 4.0))
    assert weak.alive.sum() < normal.alive.sum() < strong.alive.sum()
    assert strong.alive[:2].tolist() == [True, False]
    assert (develop(importance, corr, support=4.0, gamma=0).alive == normal.alive).all()


def test_result_does_not_depend_on_channel_order():
    importance, corr = random_layer(64)
    order = np.random.default_rng(1).permutation(64)
    shuffled = develop(importance[order], corr[np.ix_(order, order)])
    assert (shuffled.alive == develop(importance, corr).alive[order]).all()


def test_strong_diffuse_competition_stays_finite():
    layer = develop(*random_layer(256), p=1, lam=2, eta0=1.0)
    assert np.isfinite(layer.abundance).all() and (layer.abundance >= 0).all()
    assert (layer.abundance[~layer.alive] == 0).all()


def test_empty_layer_is_reported():
    layer = develop(np.ones(16), np.eye(16), kappa=5)
    assert layer.is_empty
    assert not layer.step(np.ones(16), np.eye(16)).any()


def test_bad_inputs_are_rejected():
    layer = TrophicLayer("x", 2, TrophicParams(), LUT)
    for importance, corr in (([1.0], np.eye(2)), ([1.0, np.nan], np.eye(2)), ([1.0, -1.0], np.eye(2))):
        with pytest.raises(ValueError):
            layer.step(importance, corr)
    with pytest.raises(ValueError):
        TrophicParams(beta=1.0)
    with pytest.raises(ValueError):
        TrophicLayer("x", 2, TrophicParams(), LUT, support=0)
