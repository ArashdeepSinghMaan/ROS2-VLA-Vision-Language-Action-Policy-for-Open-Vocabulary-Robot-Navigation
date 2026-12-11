"""Vision + semantic-map + state encoders producing transformer tokens."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(cin, cout, s):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, s, 1), nn.GroupNorm(8, cout), nn.GELU())


class VisionEncoder(nn.Module):
    """RGB (B,3,96,96) uint8/float -> (B, 36, d) tokens (6x6 patch grid)."""

    def __init__(self, d=96):
        super().__init__()
        self.net = nn.Sequential(conv(3, 32, 2), conv(32, 48, 2), conv(48, 64, 2), conv(64, d, 2))
        self.pos = nn.Parameter(torch.randn(1, 36, d) * 0.02)
        self.register_buffer("mean", torch.tensor([0.45, 0.45, 0.4]).view(1, 3, 1, 1))

    def forward(self, img):
        x = img.float() / 255.0 - self.mean
        x = self.net(x)                        # B,d,6,6
        return x.flatten(2).transpose(1, 2) + self.pos


def warp_to_world(img, state, res=0.25, n_cells=32, samples_per_cell=2, img_size=96, px_per_cell=2.0):
    """Inverse-warp the robot-centred, heading-aligned image into the world grid.

    Known-geometry BEV lifting (the camera extrinsics are fixed; the pose comes from the
    robot state). Returns (B, 3, n_cells*spc, n_cells*spc) float in [0, 1]; areas outside
    the field of view are zero.
    """
    B = img.shape[0]
    m = n_cells * samples_per_cell
    g = (torch.arange(m, device=img.device, dtype=torch.float32) + 0.5) / samples_per_cell  # cell units
    rows, cols = torch.meshgrid(g, g, indexing="ij")
    rx = state[:, 0] / res  # robot position in cell units (cell-centre coordinates)
    ry = state[:, 1] / res
    th = state[:, 2] + math.pi / 2
    dc = cols[None] - rx[:, None, None]
    dr = rows[None] - ry[:, None, None]
    c, s = torch.cos(th)[:, None, None], torch.sin(th)[:, None, None]
    u = px_per_cell * (c * dc + s * dr) + img_size / 2
    v = px_per_cell * (-s * dc + c * dr) + img_size / 2
    grid = torch.stack([(2 * u + 1) / img_size - 1, (2 * v + 1) / img_size - 1], -1)
    return F.grid_sample(img.float() / 255.0, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


class WorldImageEncoder(nn.Module):
    """World-aligned RGB (B,3,64,64) -> (B,64,d) tokens on the shared 8x8 world grid."""

    def __init__(self, d=96):
        super().__init__()
        self.net = nn.Sequential(conv(3, 32, 2), conv(32, 64, 2), conv(64, d, 2))

    def forward(self, img, state):
        x = warp_to_world(img, state) - 0.4
        return self.net(x).flatten(2).transpose(1, 2)


class MapEncoder(nn.Module):
    """Semantic grid (B,32,32) class ids -> (B, 64, d) world-anchored tokens (8x8)."""

    def __init__(self, num_classes, d=96):
        super().__init__()
        self.nc = num_classes
        self.net = nn.Sequential(conv(num_classes, 32, 1), conv(32, 64, 2), conv(64, d, 2))

    def forward(self, sem):
        x = F.one_hot(sem.long(), self.nc).permute(0, 3, 1, 2).float()
        x = self.net(x)                        # B,d,8,8
        return x.flatten(2).transpose(1, 2)


class StateEncoder(nn.Module):
    """s_t = [x, y, yaw, v, w] -> (B, 1, d)."""

    def __init__(self, d=96, world_size=8.0):
        super().__init__()
        self.ws = world_size
        self.mlp = nn.Sequential(nn.Linear(6, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, s):
        x = torch.stack([s[:, 0] / self.ws * 2 - 1, s[:, 1] / self.ws * 2 - 1,
                         torch.sin(s[:, 2]), torch.cos(s[:, 2]), s[:, 3], s[:, 4]], 1)
        return self.mlp(x).unsqueeze(1)


def world_pos_embedding(d, n=8):
    """Fixed 2D sinusoidal embedding for the 8x8 world grid (shared by map + query tokens)."""
    pe = torch.zeros(n * n, d)
    q = d // 4
    freqs = torch.exp(torch.arange(q) * (-math.log(100.0) / q))
    ys, xs = torch.meshgrid(torch.arange(n).float(), torch.arange(n).float(), indexing="ij")
    ys, xs = ys.flatten()[:, None], xs.flatten()[:, None]
    pe[:, 0:q], pe[:, q:2 * q] = torch.sin(xs * freqs), torch.cos(xs * freqs)
    pe[:, 2 * q:3 * q], pe[:, 3 * q:] = torch.sin(ys * freqs), torch.cos(ys * freqs)
    return pe.unsqueeze(0)
