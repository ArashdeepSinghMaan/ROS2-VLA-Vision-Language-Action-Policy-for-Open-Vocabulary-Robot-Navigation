"""Expert demonstrations: privileged planner trajectories -> (observation, action) samples."""
from __future__ import annotations

import math

import numpy as np

from .language import make_instruction
from .planner import AStarPlanner
from .world import (AVOIDABLE, TASKS, egocentric_view, generate_scene, goal_cell_for,
                    perceive_semantic_map, render_world, robot_state)

ACTION_TYPES = ["GO_TO", "STOP", "REPLAN", "RECOVER"]  # REPLAN/RECOVER issued by runtime
LIGHTING = {"train": (0.75, 1.15), "unseen_lighting": (0.35, 0.55)}


def heading(a, b):
    return math.atan2(b[0] - a[0], b[1] - a[1])  # (row, col) -> yaw in world frame


def sample_from_scene(scene, rng, robot_rc, yaw, lang_split="train", light="train",
                      map_noise=0.03):
    world = render_world(scene, rng)
    tint = 0.2 if light == "unseen_lighting" else 0.06
    img = egocentric_view(world, robot_rc, yaw, rng, lighting=LIGHTING[light], tint=tint)
    sem = perceive_semantic_map(scene, rng, map_noise)
    state = robot_state(robot_rc, yaw, v=float(rng.uniform(0, 0.3)), w=float(rng.normal(0, 0.1)))
    text = make_instruction(scene, rng, lang_split)
    avoid = np.array([a in scene.avoid for a in AVOIDABLE], np.float32)
    if scene.target is None:
        act, xy, tyaw = 1, (0.0, 0.0), 0.0
    else:
        act = 0
        xy = scene.target.center_xy
        tyaw = heading(robot_rc, scene.target.center_rc)
    return dict(image=img, semmap=sem.astype(np.uint8), semmap_clean=scene.terrain.astype(np.uint8), state=state, instruction=text,
                task=TASKS.index(scene.task), action=act,
                target=np.array([xy[0], xy[1], tyaw], np.float32), avoid=avoid)


def collect_scene(rng, task, planner, per_scene=4, lang_split="train", light="train"):
    scene = None
    for _ in range(50):
        scene = generate_scene(rng, task, planner)
        if scene is not None:
            break
    if scene is None:
        return []
    poses = [(scene.robot_rc, scene.robot_yaw)]
    if scene.target is not None and per_scene > 1:
        path = planner.plan(scene.terrain, scene.robot_rc,
                            goal_cell_for(scene.terrain, scene.target), avoid=scene.avoid)
        if path and len(path) > 4:
            idx = sorted(rng.choice(np.arange(1, len(path) - 2), size=min(per_scene - 1, len(path) - 3),
                                    replace=False))
            for i in idx:
                yaw = heading(path[i - 1], path[i]) + rng.normal(0, 0.4)
                poses.append((tuple(path[i]), float(yaw)))
    elif per_scene > 1:  # STOP scenes: random extra poses
        for _ in range(per_scene - 1):
            poses.append((scene.robot_rc, float(rng.uniform(-math.pi, math.pi))))
    return [sample_from_scene(scene, rng, p, y, lang_split, light) for p, y in poses]


def collect(n_scenes, seed, per_scene=4, lang_split="train", light="train"):
    rng = np.random.default_rng(seed)
    planner = AStarPlanner()
    out = []
    for i in range(n_scenes):
        out += collect_scene(rng, TASKS[i % len(TASKS)], planner, per_scene, lang_split, light)
    return out
