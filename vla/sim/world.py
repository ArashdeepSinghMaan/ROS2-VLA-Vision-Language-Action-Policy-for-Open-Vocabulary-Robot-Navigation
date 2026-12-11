"""Lightweight 2D semantic-terrain world ("VLA-Lite" simulator).

This is a fast, dependency-light stand-in for the Gazebo Harmonic world described in
the README. It reproduces the pieces the VLA policy actually consumes:

* an egocentric RGB camera image (rendered top-down, rotated into the robot frame,
  with lighting / tint / sensor-noise randomisation),
* a global semantic grid map as produced by a segmentation + projection pipeline
  (with configurable per-cell label noise to mimic YOLO11-Seg errors),
* robot state  s_t = [x, y, yaw, v, w],
* a natural-language instruction and the expert target action.

World: 32 x 32 cells at 0.25 m/cell (8 m x 8 m). World frame: x = column * RES,
y = row * RES (row axis points "down" in images).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

N = 32
RES = 0.25  # metres per cell
WORLD_SIZE = N * RES

# ---------------------------------------------------------------- semantic classes
TERRAIN = ["road", "grass", "dirt", "gravel", "mud", "puddle", "rubble",
           "trench", "stairs", "bushes", "trees"]
OBJECTS = ["container", "box", "truck", "sign"]
CLASSES = TERRAIN + OBJECTS                      # 15 semantic map classes
CID = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

COLORS = ["red", "blue", "green", "yellow"]
COLOR_RGB = {"red": (205, 45, 40), "blue": (40, 75, 210),
             "green": (45, 170, 70), "yellow": (225, 205, 45)}

# Hazards that an instruction can ask the robot to avoid (multi-label head).
AVOIDABLE = ["mud", "puddle", "rubble", "grass", "gravel"]
# Cells a ground robot cannot enter.
LETHAL = {"trench", "stairs", "bushes", "trees"} | set(OBJECTS)
LETHAL_IDS = np.array(sorted(CID[c] for c in LETHAL))
# Default traversal cost (Nav2-style costmap layer from the semantic map).
TRAVERSAL_COST = {"road": 1.0, "grass": 1.4, "dirt": 1.2, "gravel": 1.3,
                  "mud": 2.5, "puddle": 3.0, "rubble": 2.5}

TERRAIN_RGB = {
    "road": (112, 112, 112), "grass": (78, 138, 62), "dirt": (139, 101, 62),
    "gravel": (165, 158, 146), "mud": (88, 64, 40), "puddle": (62, 112, 155),
    "rubble": (125, 104, 92), "trench": (28, 24, 20), "stairs": (196, 186, 166),
    "bushes": (42, 92, 40), "trees": (22, 66, 26),
}

TASKS = ["A_object", "B_attribute", "C_spatial", "D_terrain", "E_multi", "STOP"]


@dataclass
class Obj:
    cls: str
    color: str
    r: int  # top-left cell
    c: int

    @property
    def center_rc(self):
        return (self.r + 1.0, self.c + 1.0)  # 2x2 footprint centre (cell units)

    @property
    def center_xy(self):
        r, c = self.center_rc
        return (c * RES, r * RES)


@dataclass
class Scene:
    terrain: np.ndarray                    # (N,N) int class ids, objects included
    objects: list
    stairs_rc: tuple
    trees_rc: list
    robot_rc: tuple
    robot_yaw: float
    task: str = ""
    target: Obj | None = None
    avoid: list = field(default_factory=list)
    relation: str | None = None           # "stairs" | "tree" | None
    absent_desc: tuple | None = None      # (color, cls) for STOP episodes


# ---------------------------------------------------------------- helpers
def _blob(mask_shape, rng, r0, c0, rad):
    rr, cc = np.mgrid[0:mask_shape[0], 0:mask_shape[1]]
    noise = rng.normal(0, 0.6, mask_shape)
    return ((rr - r0) ** 2 + (cc - c0) ** 2) ** 0.5 + noise < rad


def _base_terrain(rng):
    seeds = rng.integers(0, N, size=(6, 2))
    kinds = rng.choice(["road", "grass", "dirt", "gravel"], size=6)
    rr, cc = np.mgrid[0:N, 0:N]
    d = np.stack([(rr - s[0]) ** 2 + (cc - s[1]) ** 2 for s in seeds])
    lab = np.argmin(d, axis=0)
    t = np.vectorize(lambda i: CID[kinds[i]])(lab).astype(np.int64)
    return t


def is_lethal(cls_id):
    return np.isin(cls_id, LETHAL_IDS)


def dist_rc(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _free_cells(terr, margin=1):
    ok = ~is_lethal(terr)
    ok[:margin, :] = ok[-margin:, :] = False
    ok[:, :margin] = ok[:, -margin:] = False
    return np.argwhere(ok)


def _place_object(terr, rng, objs, cls, color, near=None, far=None, tries=400):
    for _ in range(tries):
        r, c = rng.integers(2, N - 3, size=2)
        foot = terr[r:r + 2, c:c + 2]
        if is_lethal(foot).any() or np.isin(foot, [CID["mud"], CID["puddle"], CID["rubble"]]).any():
            continue
        ctr = (r + 1.0, c + 1.0)
        if any(dist_rc(ctr, o.center_rc) < 6 for o in objs):
            continue
        if near is not None and dist_rc(ctr, near) > 5.5:
            continue
        if far is not None and dist_rc(ctr, far) < 10:
            continue
        o = Obj(cls, color, int(r), int(c))
        terr[r:r + 2, c:c + 2] = CID[cls]
        objs.append(o)
        return o
    return None


# ---------------------------------------------------------------- scene generation
def generate_scene(rng: np.random.Generator, task: str, planner=None) -> Scene | None:
    """Generate a random scene for a benchmark task. Returns None if sampling failed."""
    terr = _base_terrain(rng)
    # landmarks: stairs block near an edge, a few trees, bushes, maybe a trench
    side = rng.integers(4)
    if side == 0:
        sr, sc = 1, rng.integers(4, N - 8)
    elif side == 1:
        sr, sc = N - 5, rng.integers(4, N - 8)
    elif side == 2:
        sr, sc = rng.integers(4, N - 8), 1
    else:
        sr, sc = rng.integers(4, N - 8), N - 5
    terr[sr:sr + 4, sc:sc + 4] = CID["stairs"]
    stairs_rc = (sr + 2.0, sc + 2.0)
    trees = []
    for _ in range(rng.integers(2, 4)):
        r, c = rng.integers(2, N - 3, size=2)
        if is_lethal(terr[r:r + 2, c:c + 2]).any() or dist_rc((r, c), stairs_rc) < 6:
            continue
        terr[r:r + 2, c:c + 2] = CID["trees"]
        trees.append((r + 1.0, c + 1.0))
    if not trees:
        return None
    for _ in range(rng.integers(0, 3)):  # small bushes
        r, c = rng.integers(1, N - 2, size=2)
        if not is_lethal(terr[r, c]):
            terr[r, c] = CID["bushes"]
    if rng.random() < 0.4:  # short trench
        r, c = rng.integers(3, N - 9, size=2)
        if rng.random() < 0.5:
            seg = terr[r, c:c + 6]
        else:
            seg = terr[r:r + 6, c]
        seg[~is_lethal(seg)] = CID["trench"]
    for _ in range(rng.integers(1, 4)):  # incidental hazard patches
        h = rng.choice(["mud", "puddle", "rubble"])
        m = _blob((N, N), rng, rng.integers(N), rng.integers(N), rng.uniform(1.5, 3.0))
        terr[m & ~is_lethal(terr)] = CID[h]

    sc_ = Scene(terr, [], stairs_rc, trees, (0, 0), 0.0, task=task)
    objs = sc_.objects

    # ---- target + distractors according to task
    cls = str(rng.choice(OBJECTS))
    color = str(rng.choice(COLORS))
    other_cls = [c for c in OBJECTS if c != cls]
    other_col = [c for c in COLORS if c != color]
    if task == "A_object":
        tgt = _place_object(terr, rng, objs, cls, color)
        for oc in rng.choice(other_cls, size=rng.integers(1, 3), replace=False):
            _place_object(terr, rng, objs, str(oc), str(rng.choice(COLORS)))
    elif task == "B_attribute":
        tgt = _place_object(terr, rng, objs, cls, color)
        for col in rng.choice(other_col, size=rng.integers(1, 3), replace=False):
            _place_object(terr, rng, objs, cls, str(col))
        _place_object(terr, rng, objs, str(rng.choice(other_cls)), color)
    elif task in ("C_spatial", "E_multi"):
        rel = "stairs" if rng.random() < 0.6 else "tree"
        anchor = stairs_rc if rel == "stairs" else trees[rng.integers(len(trees))]
        if rel == "tree":  # anchor must be the only tree near target, use nearest tree semantics
            pass
        tgt = _place_object(terr, rng, objs, cls, color, near=anchor)
        if tgt is None:
            return None
        far = _place_object(terr, rng, objs, cls, color, far=anchor)  # same class+colour
        if far is None:
            return None
        if rel == "tree" and any(dist_rc(far.center_rc, t) <= 7 for t in trees):
            return None  # "near the tree" must be unambiguous
        if rel == "tree" and dist_rc(tgt.center_rc, stairs_rc) <= 5.5:
            return None
        if rng.random() < 0.7:
            _place_object(terr, rng, objs, cls, str(rng.choice(other_col)), near=anchor)
        sc_.relation = rel
    elif task == "D_terrain":
        tgt = _place_object(terr, rng, objs, cls, color)
        _place_object(terr, rng, objs, str(rng.choice(other_cls)), str(rng.choice(COLORS)))
    elif task == "STOP":
        tgt = None
        for _ in range(rng.integers(2, 4)):
            _place_object(terr, rng, objs, str(rng.choice(OBJECTS)), str(rng.choice(COLORS)))
        present = {(o.color, o.cls) for o in objs}
        absent = [(c, k) for c in COLORS for k in OBJECTS if (c, k) not in present]
        sc_.absent_desc = tuple(absent[rng.integers(len(absent))])
    else:
        raise ValueError(task)
    if task != "STOP" and tgt is None:
        return None
    if len(objs) < 2:
        return None
    sc_.target = tgt

    # ---- robot start
    free = _free_cells(terr, margin=1)
    rng.shuffle(free)
    for r, c in free[:200]:
        if tgt is None or dist_rc((r, c), tgt.center_rc) >= 10:
            sc_.robot_rc = (int(r), int(c))
            break
    else:
        return None
    sc_.robot_yaw = float(rng.uniform(-math.pi, math.pi))

    # ---- terrain constraint: lay a hazard band across the straight line to target
    if task in ("D_terrain", "E_multi"):
        h = str(rng.choice(["mud", "puddle", "rubble"]))
        r0, c0 = sc_.robot_rc
        r1, c1 = tgt.center_rc
        mr, mc = (r0 + r1) / 2, (c0 + c1) / 2
        dr, dc = r1 - r0, c1 - c0
        L = math.hypot(dr, dc)
        pr, pc = -dc / L, dr / L  # perpendicular
        half = rng.integers(5, 8)
        for t in np.linspace(-half, half, 4 * half + 1):
            for w in np.linspace(-1.2, 1.2, 5):
                rr = int(round(mr + pr * t + dr / L * w))
                cc = int(round(mc + pc * t + dc / L * w))
                if 0 <= rr < N and 0 <= cc < N and not is_lethal(terr[rr, cc]) \
                        and dist_rc((rr, cc), sc_.robot_rc) > 2:
                    terr[rr, cc] = CID[h]
        sc_.avoid = [h]

    # ---- feasibility: a constraint-respecting path must exist
    if tgt is not None and planner is not None:
        path = planner.plan(terr, sc_.robot_rc, goal_cell_for(terr, tgt), avoid=sc_.avoid)
        if path is None:
            return None
    return sc_


def goal_cell_for(terr, obj: Obj):
    """Nearest traversable cell adjacent to an object footprint (navigation goal)."""
    best, bd = None, 1e9
    cr, cc = obj.center_rc
    for r in range(obj.r - 1, obj.r + 3):
        for c in range(obj.c - 1, obj.c + 3):
            if 0 <= r < N and 0 <= c < N and not is_lethal(terr[r, c]):
                d = dist_rc((r + 0.5, c + 0.5), (cr, cc))
                if d < bd:
                    best, bd = (r, c), d
    return best


# ---------------------------------------------------------------- rendering
PX = 3  # pixels per cell for the top-down render
IMG = 96  # egocentric camera image size (pixels)


def render_world(scene: Scene, rng: np.random.Generator) -> np.ndarray:
    """Top-down RGB render of the true world (uint8, N*PX x N*PX)."""
    lut = np.zeros((NUM_CLASSES, 3), np.uint8)
    for k, v in TERRAIN_RGB.items():
        lut[CID[k]] = v
    base = scene.terrain.copy()
    for o in scene.objects:  # objects drawn separately below
        base[o.r:o.r + 2, o.c:o.c + 2] = CID["road"]
    img = lut[base].repeat(PX, 0).repeat(PX, 1).astype(np.int16)
    img += rng.integers(-12, 13, size=img.shape[:2])[..., None].astype(np.int16)  # texture
    # stairs stripes, tree crowns
    s = (scene.terrain == CID["stairs"]).repeat(PX, 0).repeat(PX, 1)
    stripes = (np.arange(N * PX)[:, None] % 3 == 0) & s
    img[stripes] -= 50
    img = np.clip(img, 0, 255).astype(np.uint8)
    for o in scene.objects:
        y0, x0 = o.r * PX, o.c * PX
        col = COLOR_RGB[o.color]
        cv2.rectangle(img, (x0, y0), (x0 + 2 * PX - 1, y0 + 2 * PX - 1), col, -1)
        if o.cls == "container":
            cv2.rectangle(img, (x0, y0), (x0 + 2 * PX - 1, y0 + 2 * PX - 1), (20, 20, 20), 1)
        elif o.cls == "box":
            cv2.rectangle(img, (x0 + 2, y0 + 2), (x0 + 3, y0 + 3), (245, 245, 245), -1)
        elif o.cls == "truck":
            cv2.line(img, (x0, y0 + 2), (x0 + 5, y0 + 2), (15, 15, 15), 1)
        elif o.cls == "sign":
            cv2.rectangle(img, (x0, y0), (x0 + 5, y0 + 5), (245, 245, 245), 1)
    return img


def egocentric_view(world_img, robot_rc, yaw, rng, lighting=(0.75, 1.15), tint=0.06,
                    noise=6.0) -> np.ndarray:
    """Rotate/crop the world render into a robot-centred, heading-aligned image.

    Models an elevated bird's-eye camera: the robot sits at the image centre with its
    heading pointing "up"; the view spans 48 x 48 cells (12 m) at 2 px/cell, so parts
    of the 8 m world can fall outside the view when the robot is near a border.
    """
    r, c = robot_rc
    cx, cy = (c + 0.5) * PX, (r + 0.5) * PX
    # world heading yaw: 0 -> +x (right). Rotate so heading points up in the image.
    ang = math.degrees(yaw) + 90.0
    M = cv2.getRotationMatrix2D((cx, cy), ang, 2.0 / PX)
    M[0, 2] += IMG / 2 - cx
    M[1, 2] += IMG / 2 - cy
    out = cv2.warpAffine(world_img, M, (IMG, IMG), flags=cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    gain = rng.uniform(*lighting)
    t = 1.0 + rng.uniform(-tint, tint, size=3)
    out = out.astype(np.float32) * gain * t + rng.normal(0, noise, out.shape)
    cv2.circle(out, (IMG // 2, IMG // 2), 1, (255, 255, 255), -1)  # robot marker
    return np.clip(out, 0, 255).astype(np.uint8)


def perceive_semantic_map(scene: Scene, rng, flip_prob=0.03) -> np.ndarray:
    """Global semantic grid map as produced by segmentation + projection.

    Noise model: each cell independently flips to a random class with probability
    `flip_prob` (segmentation / projection errors). Object instance colour is NOT
    in the map -- colour must come from the RGB image.
    """
    m = scene.terrain.copy()
    flip = rng.random(m.shape) < flip_prob
    m[flip] = rng.integers(0, NUM_CLASSES, size=int(flip.sum()))
    return m


def robot_state(robot_rc, yaw, v=0.0, w=0.0):
    r, c = robot_rc
    return np.array([(c + 0.5) * RES, (r + 0.5) * RES, yaw, v, w], np.float32)
