"""Export the VLA policy to ONNX (LoRA weights merged) and check numerical parity.

    python deployment/export_onnx.py --checkpoint checkpoints/full/best.pt --out deployment/vla_policy.onnx
Next step on the Jetson: deployment/build_engine.sh (TensorRT, FP16 / INT8).
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vla.models.lora import merge_lora  # noqa: E402
from vla.sim.world import IMG, N  # noqa: E402
from vla.models.language_encoder import MAX_TOKENS, MAX_TRIGRAMS  # noqa: E402
from vla.training.train import load_policy  # noqa: E402

OUTPUTS = ["action_logits", "avoid_logits", "goal_logits", "goal_offset", "yaw_sc", "xy", "yaw"]


class ExportWrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, image, ids, tri, state, semmap):
        o = self.m(image, ids, tri, state, semmap)
        return tuple(o[k] for k in OUTPUTS)


def dummy_inputs(b=1):
    return (torch.randint(0, 255, (b, 3, IMG, IMG), dtype=torch.uint8),
            torch.randint(1, 20, (b, MAX_TOKENS)), torch.randint(1, 2000, (b, MAX_TOKENS, MAX_TRIGRAMS)),
            torch.rand(b, 5) * 4, torch.randint(0, 15, (b, N, N)))


def export(checkpoint, out):
    model, _, _ = load_policy(checkpoint)
    merge_lora(model)
    w = ExportWrapper(model).eval()
    x = dummy_inputs()
    torch.onnx.export(w, x, out, input_names=["image", "ids", "tri", "state", "semmap"],
                      output_names=OUTPUTS, opset_version=17, dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    ref = w(*x)
    got = sess.run(None, {k: v.numpy() for k, v in zip(["image", "ids", "tri", "state", "semmap"], x)})
    err = max(float(np.abs(r.detach().numpy() - g).max()) for r, g in zip(ref, got)
              if r.dtype.is_floating_point)
    print(f"exported {out}  max |torch - onnxruntime| = {err:.2e}")
    return err


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/full/best.pt")
    ap.add_argument("--out", default="deployment/vla_policy.onnx")
    a = ap.parse_args()
    export(a.checkpoint, a.out)
