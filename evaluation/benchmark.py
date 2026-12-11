"""Full benchmark: baselines, VLA ablations, generalization splits, adaptation study.

    python evaluation/benchmark.py --episodes-per-task 50
Writes experiments/results/{results.json, results.md, *.png}.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation.closed_loop import make_scenes  # noqa: E402
from evaluation.evaluate_navigation import SCENE_SEED, evaluate, get_agent  # noqa: E402
from vla.sim.world import TASKS  # noqa: E402
from vla.training.dataset import VLADataset  # noqa: E402
from vla.training.metrics import evaluate_open_loop  # noqa: E402
from vla.training.train import load_policy  # noqa: E402

OUT = "experiments/results"
VLA_RUNS = {
    "full": "VLA (RGB + Lang + State + Map)",
    "rgb_lang_state": "VLA w/o map (RGB + Lang + State)",
    "rgb_lang_map": "VLA w/o state (RGB + Lang + Map)",
    "rgb_lang": "VLA RGB + Lang only",
    "no_language": "VLA w/o language (RGB + State + Map)",
}
ADAPT_RUNS = {"source_pretrain": "Source model (no adaptation)", "adapt_frozen": "Frozen backbone, heads only",
              "adapt_lora": "LoRA r=8 + heads", "adapt_full": "Full fine-tune"}
BASELINES = {"oracle": "Nav2 with oracle goal (Baseline 1)", "detector": "Detector + Nav2 (Baseline 2)",
             "rule_parser": "Rule parser + perception + Nav2 (Baseline 3*)"}


class Timed:
    def __init__(self, agent):
        self.agent, self.ts = agent, []

    def act(self, obs):
        t = time.perf_counter()
        a = self.agent.act(obs)
        self.ts.append((time.perf_counter() - t) * 1000)
        return a


def ci95(p, n):
    return 1.96 * math.sqrt(max(p * (1 - p), 1e-9) / n)


def run(agent, scenes, lang="train", light="train"):
    ta = Timed(agent)
    s, eps = evaluate(ta, lang_split=lang, light=light, scenes=scenes)
    s["latency_ms"] = float(np.mean(ta.ts))
    s["success_ci95"] = ci95(s["success_rate"], s["n"])
    s["failures"] = failure_breakdown(eps)
    return s


def failure_breakdown(eps):
    """README section 30: categorise every unsuccessful episode (first matching cause)."""
    cats = {}
    for e in eps:
        if e["success"]:
            continue
        if e["task"] == "STOP":
            c = "false GO_TO on unsatisfiable instruction"
        elif not e["grounded"] and e.get("waypoint_err") is None:
            c = "false STOP"
        elif not e["grounded"]:
            c = "incorrect object grounding"
        elif e["violation"]:
            c = "terrain-constraint violation"
        elif e["collision"]:
            c = "collision (segmentation error)"
        else:
            c = "did not reach goal (replan/timeout)"
        cats[c] = cats.get(c, 0) + 1
    return cats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes-per-task", type=int, default=50)
    a = ap.parse_args()
    torch.set_num_threads(2)
    os.makedirs(OUT, exist_ok=True)
    scenes = make_scenes(a.episodes_per_task, SCENE_SEED)
    R = {"episodes": len(scenes), "closed_loop": {}, "generalization": {}, "open_loop": {}, "adaptation": {}}

    agents = {k: (BASELINES[k], get_agent(baseline=k)) for k in BASELINES}
    for k in VLA_RUNS:
        p = f"checkpoints/{k}/best.pt"
        if os.path.exists(p):
            agents[k] = (VLA_RUNS[k], get_agent(checkpoint=p))
    for k, (name, ag) in agents.items():
        R["closed_loop"][k] = {"name": name, **run(ag, scenes)}
        print(k, json.dumps({m: R["closed_loop"][k][m] for m in ("success_rate", "grounding_acc", "collision_rate")}), flush=True)

    for k in ("full", "rule_parser", "detector"):
        if k not in agents:
            continue
        R["generalization"][k] = {"name": agents[k][0], "seen": R["closed_loop"][k]["success_rate"]}
        for lang, light in (("unseen_phrasing", "train"), ("unseen_vocab", "train"), ("train", "unseen_lighting")):
            key = lang if light == "train" else light
            R["generalization"][k][key] = run(agents[k][1], scenes, lang, light)["success_rate"]
        print("gen", k, R["generalization"][k], flush=True)

    for k in list(VLA_RUNS) + list(ADAPT_RUNS):
        p = f"checkpoints/{k}/best.pt"
        if not os.path.exists(p):
            continue
        model, tok, ck = load_policy(p)
        R["open_loop"][k] = {}
        for split in ("test", "test_unseen_phrasing", "test_unseen_vocab", "test_unseen_lighting"):
            m = evaluate_open_loop(model, VLADataset(f"dataset/{split}.npz", tok))
            R["open_loop"][k][split] = m
        R["open_loop"][k]["params"] = sum(p.numel() for p in model.parameters())

    for k, name in ADAPT_RUNS.items():
        p = f"checkpoints/{k}/best.pt"
        if not os.path.exists(p):
            continue
        model, tok, ck = load_policy(p)
        log_p = f"checkpoints/{k}/train_log.json"
        trainable = None
        if os.path.exists(f"experiments/logs/{k}.log"):
            first = open(f"experiments/logs/{k}.log").readline()
            if "trainable=" in first:
                trainable = int(first.split("trainable=")[1].split()[0].replace(",", ""))
        s = run(get_agent(checkpoint=p), scenes)
        R["adaptation"][k] = {"name": name, "trainable_params": trainable, "success_rate": s["success_rate"],
                              "success_ci95": s["success_ci95"],
                              "success_D_E": float(np.mean([s["per_task"]["D_terrain"]["success_rate"],
                                                            s["per_task"]["E_multi"]["success_rate"]])),
                              "success_A_C_STOP": float(np.mean([s["per_task"][t]["success_rate"] for t in
                                                                 ("A_object", "B_attribute", "C_spatial", "STOP")])),
                              "violation_rate": s["violation_rate"]}
        print("adapt", k, R["adaptation"][k], flush=True)

    json.dump(R, open(f"{OUT}/results.json", "w"), indent=1)
    plots(R)
    print("wrote", f"{OUT}/results.json")


def plots(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [k for k in ("oracle", "detector", "rule_parser", "rgb_lang", "rgb_lang_state", "rgb_lang_map", "full")
            if k in R["closed_loop"]]
    fig, ax = plt.subplots(figsize=(11, 5))
    w = 0.8 / len(keys)
    cmap = plt.get_cmap("tab10")
    for i, k in enumerate(keys):
        vals = [R["closed_loop"][k]["per_task"][t]["success_rate"] for t in TASKS]
        ax.bar(np.arange(len(TASKS)) + i * w - 0.4 + w / 2, vals, w, label=R["closed_loop"][k]["name"], color=cmap(i))
    ax.set_xticks(range(len(TASKS)), [t.replace("_", "\n") for t in TASKS])
    ax.set_ylabel("Strict success rate")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7.5, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.set_title("Closed-loop success by task (VLA-Lite benchmark, 50 episodes per task)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/success_by_task.png", dpi=150)

    if R["generalization"]:
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        conds = ["seen", "unseen_phrasing", "unseen_vocab", "unseen_lighting"]
        gk = list(R["generalization"])
        w = 0.8 / len(gk)
        for i, k in enumerate(gk):
            ax.bar(np.arange(4) + i * w - 0.4 + w / 2, [R["generalization"][k][c] for c in conds], w,
                   label=R["generalization"][k]["name"], color=cmap(i + 1))
        ax.set_xticks(range(4), ["seen", "unseen\nphrasing", "unseen\nvocabulary", "unseen\nlighting"])
        ax.set_ylabel("Strict success rate")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title("Generalization")
        fig.tight_layout()
        fig.savefig(f"{OUT}/generalization.png", dpi=150)


if __name__ == "__main__":
    main()
