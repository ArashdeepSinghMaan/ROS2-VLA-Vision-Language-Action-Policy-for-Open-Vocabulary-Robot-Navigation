"""In-memory dataset for VLA-Lite .npz shards."""
import numpy as np
import torch
from torch.utils.data import Dataset

from ..models.action_head import GRID
from ..sim.world import WORLD_SIZE


class VLADataset(Dataset):
    def __init__(self, path, tokenizer):
        d = np.load(path)
        self.image = torch.from_numpy(d["image"]).permute(0, 3, 1, 2).contiguous()  # uint8
        self.semmap = torch.from_numpy(d["semmap"])
        self.semmap_clean = torch.from_numpy(d["semmap_clean"]) if "semmap_clean" in d else None
        self.state = torch.from_numpy(d["state"])
        self.action = torch.from_numpy(d["action"]).long()
        self.target = torch.from_numpy(d["target"])
        self.avoid = torch.from_numpy(d["avoid"])
        self.task = torch.from_numpy(d["task"]).long()
        self.instruction = list(d["instruction"])
        ids, tri = tokenizer.encode_batch(self.instruction)
        self.ids, self.tri = torch.from_numpy(ids), torch.from_numpy(tri)
        cell = WORLD_SIZE / GRID
        cx = (self.target[:, 0] / cell).long().clamp(0, GRID - 1)
        cy = (self.target[:, 1] / cell).long().clamp(0, GRID - 1)
        self.goal_cell = cy * GRID + cx

    def __len__(self):
        return len(self.state)

    def __getitem__(self, i):
        return {k: getattr(self, k)[i] for k in
                ("image", "ids", "tri", "state", "semmap", "action", "target", "avoid", "goal_cell", "task")}
