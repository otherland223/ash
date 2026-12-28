"""Pure parts: RAM parsing, global coordinates, API cost, Claude's tools."""
import numpy as np
import pytest

from gb_nav_jepa import agent, data, ram


class FakePyBoy:
    def __init__(self):
        self.memory = bytearray(0x10000)


def test_read_state_parses_position_and_map():
    pb = FakePyBoy()
    pb.memory[ram.CUR_MAP], pb.memory[ram.X_COORD], pb.memory[ram.Y_COORD] = 0x0D, 7, 9
    pb.memory[ram.FACING] = 12
    s = ram.read_state(pb)
    assert (s.map_id, s.x, s.y) == (0x0D, 7, 9)
    assert s.pos == (0x0D, 7, 9)


def test_global_xy_uses_map_offsets_and_flags_indoor_maps():
    m = np.array([0x0C, 0x0D, 0xFE])  # route 1, route 2, a map without an offset
    gx, gy, valid = data.global_xy(m, np.array([3, 3, 3]), np.array([4, 4, 4]))
    ox, oy = data.MAP_OFFSETS[0x0D]
    assert valid.tolist() == [True, True, False]
    assert (gx[1], gy[1]) == (3 + ox, 4 + oy)


def test_api_cost_matches_the_price_table():
    t = {"input": 1_000_000, "output": 1_000_000, "cache_read": 1_000_000, "cache_write": 1_000_000}
    pin, pout = agent.PRICES["claude-haiku-5-5"]
    assert agent.api_cost("claude-haiku-5-5", t) == pytest.approx(pin + pout + 0.1 * pin + 1.25 * pin)
    pin, pout = agent.PRICES["claude-opus-5-6"]
    assert agent.api_cost("claude-opus-5-6", t) == pytest.approx(pin + pout + 0.05 * pin + 1.25 * pin)


def test_unknown_model_costs_nothing_rather_than_crashing():
    assert agent.api_cost("some-model", {"input": 1, "output": 1, "cache_read": 1, "cache_write": 1}) == 0


@pytest.fixture
def places():
    return agent.Places(["gate", "forest_exit"], ["the gate north", "the forest exit"],
                        np.zeros((2, 144, 160), np.uint8), np.array([[0, 0], [5, 5]]))


def names(tools):
    return [t["name"] for t in tools]


def test_minimal_mode_has_only_press(places):
    assert names(agent.tools_for("minimal", places)) == ["press"]


def test_hints_mode_lists_places_but_has_no_navigator(places):
    tools = agent.tools_for("hints", places)
    assert names(tools) == ["press"]
    assert "forest_exit" in tools[0]["description"]


def test_nav_mode_adds_go_to_with_the_places(places):
    tools = agent.tools_for("nav", places)
    assert "go_to" in names(tools)
    go_to = next(t for t in tools if t["name"] == "go_to")
    assert "gate" in go_to["description"]
