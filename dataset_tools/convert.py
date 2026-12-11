"""Convert between the episode-folder layout (README §13) and training .npz shards.

    python dataset_tools/convert.py --input dataset/train.npz --output dataset_episodes --to-episodes 20
    python dataset_tools/convert.py --input dataset_episodes --output dataset/custom.npz --to-npz
Episode folder layout: <out>/train/episode_XXXXXX/{frames/frame_00000.png, semantic/frame_00000.png,
robot_state.json, trajectory.json}
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np


def to_episodes(npz, out, limit):
    d = np.load(npz)
    n = min(limit or len(d["state"]), len(d["state"]))
    for i in range(n):
        ep = os.path.join(out, "train", f"episode_{i:06d}")
        os.makedirs(f"{ep}/frames", exist_ok=True)
        os.makedirs(f"{ep}/semantic", exist_ok=True)
        cv2.imwrite(f"{ep}/frames/frame_00000.png", d["image"][i][..., ::-1])
        cv2.imwrite(f"{ep}/semantic/frame_00000.png", d["semmap"][i])
        s = d["state"][i].tolist()
        json.dump({"x": s[0], "y": s[1], "yaw": s[2], "linear_velocity": s[3], "angular_velocity": s[4]},
                  open(f"{ep}/robot_state.json", "w"), indent=1)
        t = d["target"][i].tolist()
        json.dump({"image": "frames/frame_00000.png", "instruction": str(d["instruction"][i]),
                   "action": ["GO_TO", "STOP"][int(d["action"][i])], "task": int(d["task"][i]),
                   "target": {"x": t[0], "y": t[1], "yaw": t[2]}, "avoid": d["avoid"][i].tolist()},
                  open(f"{ep}/trajectory.json", "w"), indent=1)
    print(f"wrote {n} episodes to {out}")


def to_npz(root, out):
    rows = []
    for ep in sorted(glob.glob(os.path.join(root, "*", "episode_*"))):
        t = json.load(open(f"{ep}/trajectory.json"))
        s = json.load(open(f"{ep}/robot_state.json"))
        rows.append(dict(
            image=cv2.imread(f"{ep}/{t['image']}")[..., ::-1],
            semmap=cv2.imread(f"{ep}/semantic/frame_00000.png", cv2.IMREAD_GRAYSCALE),
            state=np.array([s["x"], s["y"], s["yaw"], s["linear_velocity"], s["angular_velocity"]], np.float32),
            task=t.get("task", 0), action=0 if t["action"] == "GO_TO" else 1,
            target=np.array([t["target"]["x"], t["target"]["y"], t["target"]["yaw"]], np.float32),
            avoid=np.array(t["avoid"], np.float32), instruction=t["instruction"]))
    arr = {k: np.stack([r[k] for r in rows]) for k in rows[0] if k != "instruction"}
    arr["instruction"] = np.array([r["instruction"] for r in rows])
    np.savez_compressed(out, **arr)
    print(f"wrote {len(rows)} samples to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--to-episodes", type=int, nargs="?", const=0)
    ap.add_argument("--to-npz", action="store_true")
    a = ap.parse_args()
    if a.to_npz:
        to_npz(a.input, a.output)
    else:
        to_episodes(a.input, a.output, a.to_episodes)
