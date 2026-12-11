"""Latency benchmark: PyTorch eager vs ONNX Runtime (CPU), plus end-to-end decision latency
(observation render -> policy -> safety check -> A* plan).

Jetson Orin / TensorRT numbers require the target hardware and are NOT produced here.
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deployment.export_onnx import dummy_inputs, export  # noqa: E402
from evaluation.closed_loop import make_scenes  # noqa: E402
from vla.inference.policy import VLAAgent  # noqa: E402
from vla.inference.safety import SafetyValidator  # noqa: E402
from vla.sim.planner import astar, build_costmap  # noqa: E402
from vla.sim.world import egocentric_view, perceive_semantic_map, render_world, robot_state  # noqa: E402
from vla.training.train import load_policy  # noqa: E402


def timeit(fn, n=200, warmup=20):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1000)
    return {"mean_ms": float(np.mean(ts)), "p50_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/full/best.pt")
    ap.add_argument("--out", default="experiments/results/latency.json")
    a = ap.parse_args()
    torch.set_num_threads(2)
    model, tok, _ = load_policy(a.checkpoint)
    x = dummy_inputs()
    res = {"host": f"{platform.processor() or platform.machine()} ({os.cpu_count()} vCPU), no GPU",
           "params": sum(p.numel() for p in model.parameters())}
    with torch.no_grad():
        res["pytorch_fp32_cpu"] = timeit(lambda: model(*x))
    onnx_path = "deployment/vla_policy.onnx"
    res["onnx_parity_max_abs_err"] = export(a.checkpoint, onnx_path)
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    feed = {k: v.numpy() for k, v in zip(["image", "ids", "tri", "state", "semmap"], x)}
    res["onnxruntime_fp32_cpu"] = timeit(lambda: sess.run(None, feed))
    res["onnx_size_mb"] = os.path.getsize(onnx_path) / 1e6

    # end-to-end decision latency on real scenes
    scenes = make_scenes(5, 99)
    agent, val, rng = VLAAgent(model, tok), SafetyValidator(), np.random.default_rng(0)
    e2e, parts = [], {"render": [], "policy": [], "plan": []}
    for s in scenes * 4:
        t0 = time.perf_counter()
        img = egocentric_view(render_world(s, rng), s.robot_rc, s.robot_yaw, rng)
        sem = perceive_semantic_map(s, rng)
        t1 = time.perf_counter()
        act = agent.act({"image": img, "semmap": sem, "state": robot_state(s.robot_rc, s.robot_yaw),
                         "instruction": "go to the red container near the stairs and avoid the mud"})
        t2 = time.perf_counter()
        cost = build_costmap(sem, act["avoid"])
        v = val.validate(act, cost)
        if v.ok and v.goal_cell:
            astar(cost, s.robot_rc, v.goal_cell)
        t3 = time.perf_counter()
        parts["render"].append((t1 - t0) * 1000); parts["policy"].append((t2 - t1) * 1000)
        parts["plan"].append((t3 - t2) * 1000); e2e.append((t3 - t0) * 1000)
    res["end_to_end_ms"] = {"mean_ms": float(np.mean(e2e)), "p95_ms": float(np.percentile(e2e, 95)),
                            **{f"{k}_mean_ms": float(np.mean(v)) for k, v in parts.items()}}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
