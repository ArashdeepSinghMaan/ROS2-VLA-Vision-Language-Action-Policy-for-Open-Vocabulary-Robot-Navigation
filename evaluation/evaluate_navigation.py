"""Closed-loop navigation benchmark for one agent.

    python evaluation/evaluate_navigation.py --checkpoint checkpoints/full/best.pt --episodes-per-task 50
    python evaluation/evaluate_navigation.py --baseline detector
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation.baselines import DetectorPlanner, ModularRuleParser, Nav2Oracle  # noqa: E402
from evaluation.closed_loop import make_scenes, run_episode, summarize  # noqa: E402
from vla.inference.policy import VLAAgent  # noqa: E402
from vla.training.train import load_policy  # noqa: E402

BASELINES = {"oracle": Nav2Oracle, "detector": DetectorPlanner, "rule_parser": ModularRuleParser}
SCENE_SEED = 7_000_000


def get_agent(checkpoint=None, baseline=None):
    if baseline:
        return BASELINES[baseline]()
    torch.set_num_threads(2)
    model, tok, _ = load_policy(checkpoint)
    return VLAAgent(model, tok)


def evaluate(agent, n_per_task=50, lang_split="train", light="train", seed=0, scenes=None):
    scenes = scenes or make_scenes(n_per_task, SCENE_SEED)
    rng = np.random.default_rng(seed)
    results = [run_episode(copy.deepcopy(s), agent, rng, lang_split, light) for s in scenes]
    return summarize(results), results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint")
    ap.add_argument("--baseline", choices=list(BASELINES))
    ap.add_argument("--episodes-per-task", type=int, default=50)
    ap.add_argument("--language", default="train", choices=["train", "unseen_phrasing", "unseen_vocab"])
    ap.add_argument("--lighting", default="train", choices=["train", "unseen_lighting"])
    ap.add_argument("--out")
    a = ap.parse_args()
    agent = get_agent(a.checkpoint, a.baseline)
    summary, results = evaluate(agent, a.episodes_per_task, a.language, a.lighting)
    print(json.dumps(summary, indent=1))
    if a.out:
        json.dump({"summary": summary, "episodes": results}, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
