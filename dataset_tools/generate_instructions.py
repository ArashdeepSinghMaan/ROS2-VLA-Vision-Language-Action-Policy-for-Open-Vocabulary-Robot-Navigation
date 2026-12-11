"""Print sample instructions for every task and language split (README §12).

    python dataset_tools/generate_instructions.py --per-task 3 --out dataset/metadata/instructions.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vla.sim.language import make_instruction  # noqa: E402
from vla.sim.planner import AStarPlanner  # noqa: E402
from vla.sim.world import TASKS, generate_scene  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-task", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = {}
    for task in TASKS:
        out[task] = []
        while len(out[task]) < a.per_task:
            s = generate_scene(rng, task, AStarPlanner())
            if s is None:
                continue
            out[task].append({sp: make_instruction(s, rng, sp) for sp in ("train", "unseen_phrasing", "unseen_vocab")})
    print(json.dumps(out, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
