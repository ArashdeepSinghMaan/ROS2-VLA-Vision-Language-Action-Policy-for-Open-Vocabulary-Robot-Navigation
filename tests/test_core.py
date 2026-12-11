import math
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ros2_ws/src/semantic_perception"))

from vla.inference.safety import SafetyValidator  # noqa: E402
from vla.models.language_encoder import Tokenizer  # noqa: E402
from vla.models.lora import LoRALinear, apply_lora, merge_lora  # noqa: E402
from vla.models.vla_policy import VLAPolicy  # noqa: E402
from vla.sim.language import make_instruction, training_vocabulary  # noqa: E402
from vla.sim.planner import AStarPlanner, astar, build_costmap  # noqa: E402
from vla.sim.world import (CID, N, TASKS, egocentric_view, generate_scene, goal_cell_for, is_lethal,  # noqa: E402
                           render_world)


@pytest.fixture(scope="module")
def scenes():
    rng = np.random.default_rng(0)
    p = AStarPlanner()
    out = {}
    for t in TASKS:
        s = None
        while s is None:
            s = generate_scene(rng, t, p)
        out[t] = s
    return out


def test_scene_tasks(scenes):
    assert scenes["STOP"].target is None
    for t in ("D_terrain", "E_multi"):
        assert scenes[t].avoid
    assert scenes["C_spatial"].relation in ("stairs", "tree")


def test_constraint_path_exists_and_avoids(scenes):
    s = scenes["D_terrain"]
    path = AStarPlanner().plan(s.terrain, s.robot_rc, goal_cell_for(s.terrain, s.target), avoid=s.avoid)
    assert path is not None
    assert all(s.terrain[c] != CID[s.avoid[0]] for c in path)
    assert not any(is_lethal(s.terrain[c]) for c in path)


def test_render_shapes(scenes):
    rng = np.random.default_rng(1)
    s = scenes["A_object"]
    img = egocentric_view(render_world(s, rng), s.robot_rc, s.robot_yaw, rng)
    assert img.shape == (96, 96, 3) and img.dtype == np.uint8


def test_instruction_splits(scenes):
    rng = np.random.default_rng(0)
    s = scenes["E_multi"]
    tr = make_instruction(s, rng, "train").lower()
    uv = make_instruction(s, rng, "unseen_vocab").lower()
    assert s.target.color in tr and s.target.color in uv
    vocab = set(training_vocabulary())
    assert any(w not in vocab for w in Tokenizer.words(uv))


def test_astar_blocked():
    cost = np.ones((N, N))
    cost[:, 10] = np.inf
    assert astar(cost, (0, 0), (0, 20)) is None
    cost[5, 10] = 1
    assert astar(cost, (0, 0), (0, 20)) is not None


def test_safety_validator():
    v = SafetyValidator()
    cost = build_costmap(np.zeros((N, N), int))
    assert not v.validate({"action": "GO_TO", "x": 50.0, "y": 1.0, "yaw": 0}, cost).ok
    assert not v.validate({"action": "GO_TO", "x": float("nan"), "y": 1.0, "yaw": 0}, cost).ok
    cost[4, 4] = np.inf
    r = v.validate({"action": "GO_TO", "x": 1.1, "y": 1.1, "yaw": 0}, cost)
    assert r.ok and r.snapped and np.isfinite(cost[r.goal_cell])


def test_model_forward_and_ablations():
    tok = Tokenizer(training_vocabulary())
    ids, tri = tok.encode_batch(["go to the red box", "find the sign"])
    for flags in [{}, {"use_map": False}, {"use_language": False}, {"use_state": False, "use_map": False}]:
        m = VLAPolicy(len(tok.itos), d=32, layers=1, heads=4, ffn=64, **flags)
        out = m(torch.zeros(2, 3, 96, 96, dtype=torch.uint8), torch.from_numpy(ids), torch.from_numpy(tri),
                torch.zeros(2, 5), torch.zeros(2, 32, 32, dtype=torch.long))
        assert out["xy"].shape == (2, 2) and out["action_logits"].shape == (2, 2)
        assert out["avoid_logits"].shape == (2, 5)


def test_lora_merge_equivalence():
    torch.manual_seed(0)
    lin = torch.nn.Linear(8, 8)
    l = LoRALinear(lin, r=2)
    torch.nn.init.normal_(l.B)
    x = torch.randn(4, 8)
    y = l(x)
    assert torch.allclose(l.merge()(x), y, atol=1e-5)
    m = VLAPolicy(10, d=32, layers=1, heads=4, ffn=64)
    apply_lora(m.backbone, r=4)
    n_lora = sum(isinstance(x, LoRALinear) for x in m.modules())
    assert n_lora == 6
    merge_lora(m)
    assert not any(isinstance(x, LoRALinear) for x in m.modules())


def test_projection_to_grid():
    from semantic_perception.projection import project_labels_to_grid
    K = np.array([[50, 0, 32], [0, 50, 24], [0, 0, 1.0]])
    labels = np.full((48, 64), 3)
    depth = np.full((48, 64), 2.0)
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])  # camera z -> map x
    T[:3, 3] = [0, 4, 0.5]
    votes, grid = project_labels_to_grid(labels, depth, K, T, (32, 32), 0.25)
    assert votes.sum() > 0
    assert (grid[votes.sum(-1) > 0] == 3).all()
