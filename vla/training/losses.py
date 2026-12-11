"""L_total = l1 * L_action + l2 * L_waypoint (+ avoidance-constraint BCE)."""
import torch
import torch.nn.functional as F

from ..models.action_head import GRID
from ..sim.world import WORLD_SIZE


def vla_loss(out, batch, w_action=1.0, w_waypoint=1.0, w_avoid=1.0, w_yaw=0.5, w_offset=2.0):
    L_action = F.cross_entropy(out["action_logits"], batch["action"])
    L_avoid = F.binary_cross_entropy_with_logits(out["avoid_logits"], batch["avoid"])
    go = batch["action"] == 0
    if go.any():
        gc = batch["goal_cell"][go]
        L_cell = F.cross_entropy(out["goal_logits"][go], gc)
        cell = WORLD_SIZE / GRID
        b = torch.arange(len(gc))
        cell_origin = torch.stack([(gc % GRID).float(), (gc // GRID).float()], 1) * cell
        true_off = batch["target"][go, :2] - cell_origin
        L_off = F.smooth_l1_loss(out["goal_offset"][go][b, gc], true_off)
        yaw = batch["target"][go, 2]
        sc = F.normalize(out["yaw_sc"][go], dim=-1)
        L_yaw = (1 - (sc[:, 0] * torch.sin(yaw) + sc[:, 1] * torch.cos(yaw))).mean()
        L_waypoint = L_cell + w_offset * L_off + w_yaw * L_yaw
    else:
        L_waypoint = out["goal_logits"].sum() * 0
    total = w_action * L_action + w_waypoint * L_waypoint + w_avoid * L_avoid
    return total, {"action": L_action.item(), "waypoint": float(L_waypoint.detach()), "avoid": L_avoid.item()}
