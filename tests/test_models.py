"""Learned parts with random weights: the real world model, MPC on a toy model, the distance head."""
import argparse

import numpy as np
import pytest
import torch

from gb_nav_jepa.emu import MOVE_ACTIONS
from gb_nav_jepa.planner import Goal, JepaPlanner


def test_world_model_builds_encodes_and_rolls_out(tmp_path):
    pytest.importorskip("eb_jepa", reason="needs ../eb_jepa (see README, Requirements)")
    from train_jepa import build

    from gb_nav_jepa.wm import load_world_model

    args = argparse.Namespace(dim=32, sim_t=12)
    jepa = build(8, (72, 80), args)
    probe = torch.nn.Sequential(torch.nn.Linear(32, 512), torch.nn.ReLU(), torch.nn.Linear(512, 2))
    ckpt = tmp_path / "latest.pt"
    torch.save({"args": vars(args), "jepa": jepa.state_dict(), "probe": probe.state_dict(),
                "mu": torch.zeros(2), "sd": torch.ones(2)}, ckpt)
    wm = load_world_model(ckpt, "cpu")
    z = wm.encode(np.zeros((144, 160), np.uint8))
    assert z.shape == (1, 32)
    zs = wm.rollout(z[0], torch.zeros(5, 3, dtype=torch.long))
    assert zs.shape == (5, 3, 32)


class ToyWorld:
    """Embedding = position. up/down/left/right move one tile. Frames encode the position."""
    device = torch.device("cpu")
    step = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}

    def encode(self, frame):
        return torch.tensor([[float(frame[0, 0]), float(frame[0, 1])]])

    def rollout(self, z0, actions):
        d = torch.tensor([self.step[i] for i in range(4)], dtype=torch.float32)
        return z0 + torch.cumsum(d[actions], dim=1)


class ToyGameBoy:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def frame(self):
        f = np.zeros((144, 160), np.uint8)
        f[0, 0], f[0, 1] = self.x, self.y
        return f


@pytest.mark.parametrize("goal_xy, want", [((10, 7), "right"), ((3, 7), "left"), ((5, 1), "up"), ((5, 12), "down")])
def test_mpc_steps_towards_the_goal(goal_xy, want):
    planner = JepaPlanner(ToyWorld(), horizon=3)
    goal = Goal(None, *goal_xy, z=torch.tensor(goal_xy, dtype=torch.float32))
    assert planner.act(ToyGameBoy(5, 7), goal) == want


def test_mpc_reaches_the_goal_in_a_toy_world():
    planner, gb = JepaPlanner(ToyWorld(), horizon=4), ToyGameBoy(2, 2)
    goal = Goal(None, 6, 9, z=torch.tensor([6.0, 9.0]))
    for _ in range(11):
        dx, dy = ToyWorld.step[MOVE_ACTIONS.index(planner.act(gb, goal))]
        gb.x, gb.y = gb.x + dx, gb.y + dy
    assert (gb.x, gb.y) == (6, 9)


def test_distance_head_is_non_negative_and_survives_save_and_load(tmp_path):
    from train_dist import DistHead, load_dist_head

    torch.manual_seed(0)
    head = DistHead(16, 32)
    a, b = torch.randn(8, 16), torch.randn(16)
    d = head(a, b)
    assert d.shape == (8,) and bool((d >= 0).all())
    path = tmp_path / "dist_head.pt"
    torch.save({"dim": 16, "hidden": 32, "state": head.state_dict()}, path)
    assert torch.allclose(load_dist_head(path, "cpu")(a, b), d)
