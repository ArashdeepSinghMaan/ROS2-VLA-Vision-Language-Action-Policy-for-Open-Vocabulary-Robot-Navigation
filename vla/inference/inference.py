"""Standalone inference on a dataset sample or a freshly simulated scene.

    python vla/inference/inference.py --checkpoint checkpoints/full/best.pt \
        --instruction "Go to the red container near the stairs."
Without --instruction a random benchmark scene + generated instruction is used.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vla.inference.policy import VLAAgent  # noqa: E402
from vla.sim.language import make_instruction  # noqa: E402
from vla.sim.planner import AStarPlanner  # noqa: E402
from vla.sim.world import (TASKS, egocentric_view, generate_scene, perceive_semantic_map,  # noqa: E402
                           render_world, robot_state)
from vla.training.train import load_policy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/full/best.pt")
    ap.add_argument("--instruction")
    ap.add_argument("--task", default="E_multi", choices=TASKS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-image", help="write the camera view + world render to this PNG")
    a = ap.parse_args()
    torch.set_num_threads(2)
    rng = np.random.default_rng(a.seed)
    scene = None
    while scene is None:
        scene = generate_scene(rng, a.task, AStarPlanner())
    text = a.instruction or make_instruction(scene, rng)
    world = render_world(scene, rng)
    img = egocentric_view(world, scene.robot_rc, scene.robot_yaw, rng)
    model, tok, _ = load_policy(a.checkpoint)
    act = VLAAgent(model, tok).act({"image": img, "semmap": perceive_semantic_map(scene, rng),
                                    "state": robot_state(scene.robot_rc, scene.robot_yaw), "instruction": text})
    print(f"Instruction:\n{text}\n\nPredicted action:\n{act['action']}\n")
    if act["action"] == "GO_TO":
        print(f"Waypoint:\nx = {act['x']:.2f}\ny = {act['y']:.2f}\nyaw = {act['yaw']:.2f}\n")
        print(f"Avoid classes:\n{act['avoid'] or '-'}\n")
    print(f"Confidence:\n{act['confidence']:.2f}")
    if scene.target is not None:
        tx, ty = scene.target.center_xy
        print(f"\n[ground truth target: {scene.target.color} {scene.target.cls} at x={tx:.2f}, y={ty:.2f}]")
    if a.save_image:
        import cv2
        R = lambda x: cv2.resize(x[..., ::-1], (384, 384), interpolation=cv2.INTER_NEAREST)
        w = R(world).copy()
        if act["action"] == "GO_TO":
            cv2.drawMarker(w, (int(act["x"] / 8 * 384), int(act["y"] / 8 * 384)), (255, 0, 255),
                           cv2.MARKER_TILTED_CROSS, 22, 3)
        cv2.imwrite(a.save_image, np.hstack([R(img), w]))


if __name__ == "__main__":
    main()
