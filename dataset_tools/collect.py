"""Collect expert demonstrations in the VLA-Lite simulator and save them as .npz shards.

Usage:
    python dataset_tools/collect.py --out dataset --train-scenes 4000
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vla.sim.expert import collect  # noqa: E402

# split name -> (n_scenes multiplier key, seed offset, samples/scene, language split, lighting)
SPLITS = {
    "train": (1_000_000, 2, "train", "train"),
    "val": (2_000_000, 1, "train", "train"),
    "test": (3_000_000, 1, "train", "train"),
    "test_unseen_phrasing": (4_000_000, 1, "unseen_phrasing", "train"),
    "test_unseen_vocab": (5_000_000, 1, "unseen_vocab", "train"),
    "test_unseen_lighting": (6_000_000, 1, "train", "unseen_lighting"),
}


def _job(args):
    n, seed, per, lang, light = args
    return collect(n, seed, per, lang, light)


def save(samples, path):
    keys = ["image", "semmap", "semmap_clean", "state", "task", "action", "target", "avoid"]
    arrs = {k: np.stack([s[k] for s in samples]) for k in keys}
    arrs["instruction"] = np.array([s["instruction"] for s in samples])
    np.savez_compressed(path, **arrs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--train-scenes", type=int, default=4000)
    ap.add_argument("--eval-scenes", type=int, default=600)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    stats = {}
    for name, (seed, per, lang, light) in SPLITS.items():
        n = a.train_scenes if name == "train" else (a.eval_scenes // 2 if name == "val" else a.eval_scenes)
        chunks = [(n // a.workers + (i < n % a.workers), seed + i * 7919, per, lang, light)
                  for i in range(a.workers)]
        with Pool(a.workers) as p:
            samples = [s for part in p.map(_job, chunks) for s in part]
        save(samples, os.path.join(a.out, f"{name}.npz"))
        stats[name] = {"scenes": n, "samples": len(samples), "language": lang, "lighting": light}
        print(name, stats[name], flush=True)
    with open(os.path.join(a.out, "dataset_statistics.json"), "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
