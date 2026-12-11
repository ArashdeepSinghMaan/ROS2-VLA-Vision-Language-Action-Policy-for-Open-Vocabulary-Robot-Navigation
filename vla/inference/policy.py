"""Runtime wrapper: raw observation -> action dict (the /vla/action message payload)."""
import numpy as np
import torch

from ..sim.world import AVOIDABLE

ACTIONS = ["GO_TO", "STOP"]


class VLAAgent:
    name = "VLA"

    def __init__(self, model, tokenizer, avoid_threshold=0.5):
        self.model = model.eval()
        self.tok = tokenizer
        self.th = avoid_threshold
        self._cache = {}

    @torch.no_grad()
    def act(self, obs):
        text = obs["instruction"]
        if text not in self._cache:
            ids, tri = self.tok.encode(text)
            self._cache[text] = (torch.from_numpy(ids)[None], torch.from_numpy(tri)[None])
        ids, tri = self._cache[text]
        img = torch.from_numpy(np.ascontiguousarray(obs["image"])).permute(2, 0, 1)[None]
        out = self.model(img, ids, tri, torch.from_numpy(obs["state"])[None],
                         torch.from_numpy(obs["semmap"].astype(np.int64))[None])
        probs = torch.softmax(out["action_logits"][0], 0)
        a = int(probs.argmax())
        avoid_p = torch.sigmoid(out["avoid_logits"][0])
        goal_p = torch.softmax(out["goal_logits"][0], 0).max()
        return {
            "action": ACTIONS[a],
            "x": float(out["xy"][0, 0]), "y": float(out["xy"][0, 1]), "yaw": float(out["yaw"][0]),
            "avoid": [AVOIDABLE[i] for i in range(len(AVOIDABLE)) if avoid_p[i] > self.th],
            "confidence": float(probs[a] * (goal_p if a == 0 else 1.0)),
        }
