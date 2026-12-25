"""LUT and tile-cost checks. No model or download needed."""

import numpy as np

from src.common.lut import (
    JSONLatencyLUT,
    MockStepLatencyLUT,
    PairLatencyTable,
    compute_tile_costs,
    load_lut,
    save_lut,
)


def test_mock_lut_is_a_step_function():
    lut = MockStepLatencyLUT(tile_step=16)
    assert lut.get_pair_latency("x", 1, 1) == lut.get_pair_latency("x", 16, 16)
    assert lut.get_pair_latency("x", 17, 17) > lut.get_pair_latency("x", 16, 16)


def test_lone_channel_pays_a_whole_tile():
    abundances = np.linspace(2.0, 1.0, 17)
    costs = compute_tile_costs(MockStepLatencyLUT(), "x", abundances, np.ones(17, bool))
    np.testing.assert_allclose(costs[:16], 1 / 32)
    np.testing.assert_allclose(costs[16], 1 / 2)


def test_dead_channels_cost_nothing():
    alive = np.ones(32, bool)
    alive[::2] = False
    costs = compute_tile_costs(MockStepLatencyLUT(), "x", np.ones(32), alive)
    assert np.all(costs[~alive] == 0)
    np.testing.assert_allclose(costs.sum(), 1.0)


def test_lut_json_roundtrip(tmp_path):
    table = PairLatencyTable(out_channels=[16, 32], in_channels=[16, 32], latency_ms=[[1, 2], [3, 4]])
    for lut in (MockStepLatencyLUT(), JSONLatencyLUT(pairs={"x": table})):
        loaded = load_lut(save_lut(lut, tmp_path / "lut.json"))
        assert type(loaded) is type(lut)
        assert loaded.get_pair_latency("x", 20, 10) == lut.get_pair_latency("x", 20, 10)
