"""LUT and tile-cost checks. No model or download needed."""

import numpy as np

from src.common.depgraph import DepGraphGroupMap, GroupInfo
from src.common.lut import (
    ConvLatencyTable,
    JSONLatencyLUT,
    LatencyLUT,
    MockStepLatencyLUT,
    PairLatencyTable,
    PerConvLatencyLUT,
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


def test_linear_lut_has_no_artificial_tile_step_bias():
    """On a purely linear LUT, channel 17 must NOT pay a full 16-channel tile."""
    class LinearLUT(LatencyLUT):
        tile_step = 16
        metadata = {"kind": "linear_test"}

        def get_pair_latency(self, layer_id, out_ch, next_in_ch=None):
            return 0.1 * float(out_ch)

        def to_dict(self):
            return {}

    abundances = np.linspace(2.0, 1.0, 17)
    costs = compute_tile_costs(LinearLUT(), "x", abundances, np.ones(17, bool), tile_step=16)
    np.testing.assert_allclose(costs, np.full(17, 1.0 / 17.0), rtol=1e-9)


def test_dead_channels_cost_nothing():
    alive = np.ones(32, bool)
    alive[::2] = False
    costs = compute_tile_costs(MockStepLatencyLUT(), "x", np.ones(32), alive)
    assert np.all(costs[~alive] == 0)
    np.testing.assert_allclose(costs.sum(), 1.0)


def test_per_conv_lut_preserves_misaligned_penalty_and_roundtrips(tmp_path):
    # Misaligned width 9 is slower (1.4 ms) than aligned width 16 (1.0 ms)
    tbl = ConvLatencyTable(
        in_channels=[8, 9, 16],
        out_channels=[8, 9, 16],
        latency_ms=[
            [0.5, 0.9, 0.7],
            [0.8, 1.4, 1.1],
            [0.6, 1.2, 1.0],
        ],
    )
    lut = PerConvLatencyLUT(convs={"c1": tbl, "c2": tbl}, tile_step=8)
    # Querying misaligned 11 snaps to misaligned 9 (not faster aligned 8 or 16)
    assert lut.get_conv_latency("c1", 11, 11) == 1.4
    assert lut.get_conv_latency("c1", 16, 16) == 1.0

    gm = DepGraphGroupMap(
        groups=[
            GroupInfo(
                group_id="c1",
                root_name="c1",
                root_module_type="Conv2d",
                num_channels=16,
                in_channels=8,
                partition="backbone",
                member_names=["c1"],
                next_layer_names=["c2"],
                inputs_per_channel={"c2": 1},
            )
        ],
        dense_conv_widths={"c1": (8, 16), "c2": (16, 16)},
    )
    lut.bind_group_map(gm)
    # Whole-network sum: c1(8, 16)=0.7 + c2(16, 16)=1.0 = 1.7 (no double counting)
    np.testing.assert_allclose(lut.estimate_network_latency({"c1": 16}), 1.7)
    # Misaligned width 9: c1(8, 9)=0.9 + c2(9, 16)=1.1 = 2.0 > dense 1.7
    np.testing.assert_allclose(lut.estimate_network_latency({"c1": 9}), 2.0)

    loaded = load_lut(save_lut(lut, tmp_path / "per_conv.json"))
    assert isinstance(loaded, PerConvLatencyLUT)
    assert loaded.get_conv_latency("c1", 11, 11) == 1.4


def test_lut_json_roundtrip(tmp_path):
    table = PairLatencyTable(out_channels=[16, 32], in_channels=[16, 32], latency_ms=[[1, 2], [3, 4]])
    for lut in (MockStepLatencyLUT(), JSONLatencyLUT(pairs={"x": table})):
        loaded = load_lut(save_lut(lut, tmp_path / "lut.json"))
        assert type(loaded) is type(lut)
        assert loaded.get_pair_latency("x", 20, 10) == lut.get_pair_latency("x", 20, 10)
