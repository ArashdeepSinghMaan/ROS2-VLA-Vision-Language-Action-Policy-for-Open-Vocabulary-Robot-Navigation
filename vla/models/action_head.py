"""Action head: action type, terrain-avoidance constraints, waypoint (x, y, yaw).

The waypoint is predicted DETR-style from 64 world-anchored query tokens (8x8 grid of
1 m cells): a classification over cells plus a sub-cell offset. This is far easier to
learn than raw (x, y) regression from a pooled token and keeps the head usable when the
semantic-map modality is ablated (queries carry only positional information).
"""
import torch
import torch.nn as nn

GRID = 8


class ActionHead(nn.Module):
    def __init__(self, d=96, n_actions=2, n_avoid=5, world_size=8.0):
        super().__init__()
        self.ws = world_size
        self.cell = world_size / GRID
        self.action = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_actions))
        self.avoid = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_avoid))
        self.yaw = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 2))
        self.goal = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))  # logit, dx, dy
        ys, xs = torch.meshgrid(torch.arange(GRID).float(), torch.arange(GRID).float(), indexing="ij")
        self.register_buffer("cell_xy", torch.stack([xs.flatten(), ys.flatten()], 1) * self.cell)

    def forward(self, cls_tok, query_toks):
        g = self.goal(query_toks)                       # B,64,3
        logits = g[..., 0]
        offset = torch.sigmoid(g[..., 1:]) * self.cell  # within-cell offset (m)
        idx = logits.argmax(1)
        b = torch.arange(len(idx), device=idx.device)
        xy = self.cell_xy[idx] + offset[b, idx]
        pooled = (torch.softmax(logits, 1).unsqueeze(-1) * query_toks).sum(1)
        yaw_sc = self.yaw(torch.cat([cls_tok, pooled], -1))
        return {
            "action_logits": self.action(cls_tok),
            "avoid_logits": self.avoid(cls_tok),
            "goal_logits": logits,
            "goal_offset": offset,
            "yaw_sc": yaw_sc,
            "xy": xy,
            "yaw": torch.atan2(yaw_sc[:, 0], yaw_sc[:, 1]),
        }
