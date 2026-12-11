"""Validate dataset shards: shapes, dtypes, value ranges, class balance, instruction stats.

    python dataset_tools/validate.py --dataset dataset
"""
import argparse
import collections
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vla.sim.world import NUM_CLASSES, TASKS, WORLD_SIZE  # noqa: E402


def check(path):
    d = np.load(path)
    n = len(d["state"])
    errs = []
    if d["image"].shape[1:] != (96, 96, 3) or d["image"].dtype != np.uint8:
        errs.append("image shape/dtype")
    if d["semmap"].max() >= NUM_CLASSES:
        errs.append("semmap class id out of range")
    go = d["action"] == 0
    if ((d["target"][go, :2] < 0) | (d["target"][go, :2] > WORLD_SIZE)).any():
        errs.append("target outside workspace")
    if not np.isfinite(d["target"]).all() or not np.isfinite(d["state"]).all():
        errs.append("non-finite values")
    tasks = collections.Counter(TASKS[t] for t in d["task"])
    lens = [len(s.split()) for s in d["instruction"]]
    uniq = len(set(d["instruction"]))
    print(f"{os.path.basename(path)}: n={n} tasks={dict(tasks)} STOP={int((~go).sum())} "
          f"instr_len={np.mean(lens):.1f} unique_instr={uniq} -> {'OK' if not errs else errs}")
    return not errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    a = ap.parse_args()
    ok = all(check(p) for p in sorted(glob.glob(os.path.join(a.dataset, "*.npz"))))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
