"""Render closed-loop episodes of the full VLA vs. the source (no-constraint) model."""
import copy
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from evaluation.closed_loop import make_scenes, run_episode  # noqa: E402
from evaluation.evaluate_navigation import get_agent  # noqa: E402
from vla.sim.world import PX, RES, render_world  # noqa: E402

S = 10  # upscale


def draw(scene, ep, title, rng):
    img = cv2.resize(render_world(scene, np.random.default_rng(0)), (32 * S * 1, 32 * S * 1), interpolation=cv2.INTER_NEAREST)
    img = np.ascontiguousarray(img[..., ::-1])
    pts = np.array([[(c + 0.5) * S, (r + 0.5) * S] for r, c in ep["trajectory"]], np.int32)
    cv2.polylines(img, [pts], False, (255, 255, 255), 4, cv2.LINE_AA)
    cv2.polylines(img, [pts], False, (255, 0, 200), 2, cv2.LINE_AA)
    cv2.circle(img, tuple(pts[0]), 7, (255, 255, 255), -1, cv2.LINE_AA)
    for x, y in ep["waypoints"][:1]:
        cv2.drawMarker(img, (int(x / RES * S), int(y / RES * S)), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 24, 3)
    tr, tc = scene.target.center_rc
    cv2.rectangle(img, (int((tc - 1.4) * S), int((tr - 1.4) * S)), (int((tc + 1.4) * S), int((tr + 1.4) * S)), (0, 255, 0), 2)
    bar = np.full((70, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    status = f"success={ep['success']}  violation={ep['violation']}"
    cv2.putText(bar, status, (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    scenes = [s for s in make_scenes(12, 4242) if s.task == "E_multi"]
    full, src = get_agent("checkpoints/full/best.pt"), get_agent("checkpoints/source_pretrain/best.pt")
    for s in scenes:
        e1 = run_episode(copy.deepcopy(s), full, np.random.default_rng(1))
        e0 = run_episode(copy.deepcopy(s), src, np.random.default_rng(1))
        if e1["success"] and e0["violation"]:
            break
    instr = e1["instruction"]
    panel = np.hstack([draw(s, e0, "Source model (no constraint training)", None), np.full((390, 12, 3), 255, np.uint8),
                       draw(s, e1, "Full VLA", None)])
    head = np.full((40, panel.shape[1], 3), 255, np.uint8)
    cv2.putText(head, f'Instruction: "{instr}"', (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    os.makedirs("assets", exist_ok=True)
    cv2.imwrite("assets/demo_episode.png", np.vstack([head, panel]))
    print(instr)


if __name__ == "__main__":
    main()
