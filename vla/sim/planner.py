"""Nav2-lite: costmap construction from a semantic map + 8-connected A* planner.

Stands in for Nav2's global planner (NavFn/Smac) + semantic costmap layer in the
lightweight benchmark. Language-derived "avoid" classes are injected as lethal
cells -- this is how the VLA's terrain-constraint output reaches the planner.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from .world import CID, LETHAL_IDS, N, NUM_CLASSES, TRAVERSAL_COST

_SQ2 = math.sqrt(2.0)
_MOVES = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
          (-1, -1, _SQ2), (-1, 1, _SQ2), (1, -1, _SQ2), (1, 1, _SQ2)]


def build_costmap(sem_map: np.ndarray, avoid=()) -> np.ndarray:
    """Per-cell traversal cost; np.inf = lethal."""
    lut = np.full(NUM_CLASSES, np.inf)
    for k, v in TRAVERSAL_COST.items():
        lut[CID[k]] = v
    lut[LETHAL_IDS] = np.inf
    for a in avoid:
        lut[CID[a]] = np.inf
    return lut[sem_map]


class AStarPlanner:
    def plan(self, sem_map, start, goal, avoid=(), costmap=None):
        cost = build_costmap(sem_map, avoid) if costmap is None else costmap
        return astar(cost, tuple(start), tuple(goal))


def astar(cost: np.ndarray, start, goal):
    if not (0 <= goal[0] < N and 0 <= goal[1] < N) or not np.isfinite(cost[goal]):
        return None
    g = {start: 0.0}
    parent = {start: None}
    h = lambda p: math.hypot(p[0] - goal[0], p[1] - goal[1])
    openq = [(h(start), 0.0, start)]
    closed = set()
    while openq:
        _, gc, cur = heapq.heappop(openq)
        if cur in closed:
            continue
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            return path[::-1]
        closed.add(cur)
        r, c = cur
        for dr, dc, step in _MOVES:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < N and 0 <= nc < N):
                continue
            cc = cost[nr, nc]
            if not np.isfinite(cc):
                continue
            if dr and dc and (not np.isfinite(cost[r, nc]) or not np.isfinite(cost[nr, c])):
                continue  # no corner cutting
            ng = gc + step * cc
            if ng < g.get((nr, nc), 1e18):
                g[(nr, nc)] = ng
                parent[(nr, nc)] = cur
                heapq.heappush(openq, (ng + h((nr, nc)), ng, (nr, nc)))
    return None


def nearest_free(cost: np.ndarray, cell, max_r=6):
    """Snap a goal cell to the nearest finite-cost cell (safety layer helper)."""
    r0, c0 = int(round(cell[0])), int(round(cell[1]))
    best, bd = None, 1e9
    for r in range(max(0, r0 - max_r), min(N, r0 + max_r + 1)):
        for c in range(max(0, c0 - max_r), min(N, c0 + max_r + 1)):
            if np.isfinite(cost[r, c]):
                d = (r - cell[0]) ** 2 + (c - cell[1]) ** 2
                if d < bd:
                    best, bd = (r, c), d
    return best
