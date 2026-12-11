"""Camera-to-map projection of segmentation masks (README §5). Pure numpy, ROS-agnostic.

Given per-pixel class labels, an aligned depth image, pinhole intrinsics and the camera
pose in the map frame, accumulate class votes into a 2D grid and take the arg-max.
"""
import numpy as np


def backproject(depth, K):
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], -1)  # camera frame (x right, y down, z forward)


def project_labels_to_grid(labels, depth, K, T_map_cam, grid_shape, resolution, origin=(0.0, 0.0),
                           num_classes=15, max_range=6.0, votes=None):
    """Return (votes, argmax grid). `votes` may be passed in to accumulate across frames."""
    pts = backproject(depth, K).reshape(-1, 3)
    lab = labels.reshape(-1)
    ok = np.isfinite(pts[:, 2]) & (pts[:, 2] > 0.1) & (pts[:, 2] < max_range) & (lab >= 0)
    pts, lab = pts[ok], lab[ok]
    pts_h = np.c_[pts, np.ones(len(pts))]
    pm = (T_map_cam @ pts_h.T).T[:, :3]
    col = ((pm[:, 0] - origin[0]) / resolution).astype(int)
    row = ((pm[:, 1] - origin[1]) / resolution).astype(int)
    inb = (row >= 0) & (row < grid_shape[0]) & (col >= 0) & (col < grid_shape[1])
    if votes is None:
        votes = np.zeros((*grid_shape, num_classes), np.float32)
    np.add.at(votes, (row[inb], col[inb], lab[inb]), 1.0)
    grid = votes.argmax(-1).astype(np.uint8)
    return votes, grid
