"""Closed-loop episode runner: Observe -> Predict -> Validate -> Plan -> Act -> Observe.

Execution model (README §16-18):
* The agent outputs a high-level action (GO_TO waypoint + avoid-constraints, or STOP).
* The safety layer validates / snaps the waypoint against the *perceived* costmap.
* Nav2-lite (A*) plans on the perceived semantic costmap with avoid-classes lethal.
* The robot executes up to `replan_every` cells, then the agent re-observes and re-decides.
* Perception is imperfect: the semantic map carries per-cell label noise, so the plan can
  route into a real obstacle (counted as a collision; the cell is then marked by the bump
  sensor) or across forbidden terrain (counted as a constraint violation).
"""
import math

import numpy as np

from vla.inference.safety import SafetyValidator
from vla.sim.expert import LIGHTING
from vla.sim.language import make_instruction
from vla.sim.planner import astar, build_costmap
from vla.sim.world import (CID, RES, TASKS, dist_rc, egocentric_view, generate_scene, is_lethal,
                           perceive_semantic_map, render_world, robot_state)
from vla.sim.planner import AStarPlanner

SUCCESS_RADIUS_M = 0.75


def run_episode(scene, agent, rng, lang_split="train", light="train", map_noise=0.03,
                max_steps=90, replan_every=6, max_failures=3):
    instruction = make_instruction(scene, rng, lang_split)
    world = render_world(scene, rng)
    sem = perceive_semantic_map(scene, rng, map_noise)
    validator = SafetyValidator()
    pos, yaw = tuple(scene.robot_rc), scene.robot_yaw
    tint = 0.2 if light == "unseen_lighting" else 0.06
    steps, collisions, violated, failures, decisions = 0, 0, False, 0, 0
    first = None
    stopped = False
    path_len = 0.0
    traj, waypoints = [pos], []
    while steps < max_steps:
        img = egocentric_view(world, pos, yaw, rng, lighting=LIGHTING[light], tint=tint)
        obs = {"image": img, "semmap": sem, "state": robot_state(pos, yaw), "instruction": instruction,
               "_robot_rc": pos, "_oracle_target": scene.target}
        a = agent.act(obs)
        decisions += 1
        if first is None:
            first = a
        if a["action"] == "GO_TO":
            waypoints.append((a["x"], a["y"]))
        if a["action"] == "STOP":
            stopped = True
            break
        cost = build_costmap(sem, a.get("avoid", []))
        cost[pos] = max(1.0, cost[pos]) if not np.isfinite(cost[pos]) else cost[pos]
        v = validator.validate(a, cost)
        path = astar(cost, pos, v.goal_cell) if v.ok else None
        if path is None:                      # REPLAN / RECOVER
            failures += 1
            steps += 1
            if failures >= max_failures:
                break
            continue
        failures = 0
        if len(path) == 1:                    # already at the goal
            break
        for nxt in path[1:replan_every + 1]:
            steps += 1
            if is_lethal(scene.terrain[nxt]):
                collisions += 1
                sem[nxt] = scene.terrain[nxt]  # bump sensor marks the obstacle
                break
            yaw = math.atan2(nxt[0] - pos[0], nxt[1] - pos[1])
            path_len += math.hypot(nxt[0] - pos[0], nxt[1] - pos[1]) * RES
            pos = nxt
            traj.append(pos)
            if scene.avoid and scene.terrain[pos] in [CID[h] for h in scene.avoid]:
                violated = True
            if steps >= max_steps:
                break

    res = {"task": scene.task, "instruction": instruction, "steps": steps, "decisions": decisions,
           "collision": collisions > 0, "violation": violated, "path_m": path_len,
           "trajectory": traj, "waypoints": waypoints}
    if scene.target is None:
        res["reached"] = stopped
        res["grounded"] = first is not None and first["action"] == "STOP"
        res["waypoint_err"] = None
    else:
        tr, tc = scene.target.center_rc
        d = dist_rc((pos[0] + 0.5, pos[1] + 0.5), (tr, tc)) * RES
        res["reached"] = d <= SUCCESS_RADIUS_M
        res["final_dist_m"] = d
        if first["action"] == "GO_TO":
            wr, wc = first["y"] / RES, first["x"] / RES
            nearest = min(scene.objects, key=lambda o: dist_rc(o.center_rc, (wr, wc)))
            res["grounded"] = nearest is scene.target
            res["waypoint_err"] = dist_rc((wr, wc), (tr, tc)) * RES
        else:
            res["grounded"], res["waypoint_err"] = False, None
    res["success"] = bool(res["reached"] and not res["collision"] and not res["violation"])
    return res


def make_scenes(n_per_task, seed):
    rng = np.random.default_rng(seed)
    planner = AStarPlanner()
    scenes = []
    for task in TASKS:
        k = 0
        while k < n_per_task:
            s = generate_scene(rng, task, planner)
            if s is not None:
                scenes.append(s)
                k += 1
    return scenes


def summarize(results):
    def agg(rs):
        we = [r["waypoint_err"] for r in rs if r.get("waypoint_err") is not None]
        return {
            "n": len(rs),
            "success_rate": float(np.mean([r["success"] for r in rs])),
            "reach_rate": float(np.mean([r["reached"] for r in rs])),
            "grounding_acc": float(np.mean([r["grounded"] for r in rs])),
            "collision_rate": float(np.mean([r["collision"] for r in rs])),
            "violation_rate": float(np.mean([r["violation"] for r in rs if r["task"] in ("D_terrain", "E_multi")] or [0])),
            "waypoint_err_m": float(np.mean(we)) if we else None,
        }
    out = agg(results)
    out["per_task"] = {t: agg([r for r in results if r["task"] == t]) for t in TASKS}
    return out
