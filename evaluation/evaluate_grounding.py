"""Open-loop grounding / action / waypoint metrics on held-out dataset splits.

    python evaluation/evaluate_grounding.py --checkpoint checkpoints/full/best.pt --dataset dataset/test.npz
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vla.training.dataset import VLADataset  # noqa: E402
from vla.training.metrics import evaluate_open_loop  # noqa: E402
from vla.training.train import load_policy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", default="dataset/test.npz")
    a = ap.parse_args()
    torch.set_num_threads(2)
    model, tok, _ = load_policy(a.checkpoint)
    print(json.dumps(evaluate_open_loop(model, VLADataset(a.dataset, tok)), indent=1))


if __name__ == "__main__":
    main()
