"""Safety / validation layer between the VLA and the navigation stack (README §29).

Pure Python so it is shared by the offline benchmark and the ROS 2 action adapter.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..sim.planner import nearest_free


@dataclass
class ValidationResult:
    ok: bool
    goal_cell: tuple | None
    reason: str = ""
    snapped: bool = False


class SafetyValidator:
    def __init__(self, res=0.25, workspace=(0.0, 0.0, 8.0, 8.0), snap_radius_cells=6,
                 min_confidence=0.0):
        self.res = res
        self.ws = workspace
        self.snap = snap_radius_cells
        self.min_conf = min_confidence

    def validate(self, action: dict, costmap: np.ndarray) -> ValidationResult:
        if action.get("action") != "GO_TO":
            return ValidationResult(True, None, "non-motion action")
        x, y, yaw = action.get("x"), action.get("y"), action.get("yaw", 0.0)
        if any(v is None or not math.isfinite(v) for v in (x, y, yaw)):
            return ValidationResult(False, None, "invalid coordinates")
        if action.get("confidence", 1.0) < self.min_conf:
            return ValidationResult(False, None, "low confidence")
        x0, y0, x1, y1 = self.ws
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            return ValidationResult(False, None, "outside workspace")
        r = min(int(y / self.res), costmap.shape[0] - 1)
        c = min(int(x / self.res), costmap.shape[1] - 1)
        if np.isfinite(costmap[r, c]):
            return ValidationResult(True, (r, c))
        snapped = nearest_free(costmap, (y / self.res - 0.5, x / self.res - 0.5), self.snap)
        if snapped is None:
            return ValidationResult(False, None, "goal inside obstacle, no free cell nearby")
        return ValidationResult(True, snapped, "goal snapped to nearest free cell", snapped=True)
