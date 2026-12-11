"""Baseline agents for the closed-loop benchmark (README §25).

* Nav2Oracle         - Baseline 1: known goal coordinates handed to the planner (no language,
                       so no terrain constraints). Upper bound on grounding.
* DetectorPlanner    - Baseline 2: object detection (semantic map instances) + keyword class
                       match, nearest instance. No attributes, relations or constraints.
* ModularRuleParser  - Baseline 3 stand-in. The README's "VLM + Nav2" baseline needs a pretrained
                       VLM, which could not be downloaded here, so a hand-engineered modular
                       pipeline is used instead: regex parser over the training vocabulary +
                       semantic-map instances + colour read from the RGB image + geometric
                       relation check + parsed avoidance constraints.
"""
import math
import re

import cv2
import numpy as np

from vla.sim.language import HAZ_WORDS, LANDMARK_WORDS, OBJ_WORDS
from vla.sim.world import CID, COLOR_RGB, COLORS, IMG, OBJECTS, PX, RES


def instances(semmap, cls, min_area=2):
    mask = (semmap == CID[cls]).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            cx, cy = cent[i]  # (col, row) of cell indices
            out.append((cy + 0.5, cx + 0.5, int(stats[i, cv2.CC_STAT_AREA])))  # centre in cell units
    return out


def go_to(r, c, robot_rc):
    yaw = math.atan2(r - robot_rc[0], c - robot_rc[1])
    return {"action": "GO_TO", "x": c * RES, "y": r * RES, "yaw": yaw, "avoid": [], "confidence": 1.0}


STOP = {"action": "STOP", "x": 0.0, "y": 0.0, "yaw": 0.0, "avoid": [], "confidence": 1.0}


def _parse_class(text, vocab=OBJ_WORDS["train"]):
    t = text.lower()
    for cls, words in vocab.items():
        for w in words:
            if re.search(rf"\b{w}\b", t):
                return cls
    return None


class Nav2Oracle:
    name = "Nav2 (oracle goal)"

    def act(self, obs):
        tgt = obs["_oracle_target"]
        if tgt is None:
            return STOP
        r, c = tgt.center_rc
        return go_to(r, c, obs["_robot_rc"])


class DetectorPlanner:
    name = "Detector + Nav2"

    def act(self, obs):
        cls = _parse_class(obs["instruction"])
        if cls is None:
            return STOP
        inst = instances(obs["semmap"], cls)
        if not inst:
            return STOP
        rr, rc = obs["_robot_rc"]
        r, c, _ = min(inst, key=lambda i: math.hypot(i[0] - rr, i[1] - rc))
        return go_to(r, c, obs["_robot_rc"])


class ModularRuleParser:
    name = "Rule parser + perception + Nav2"

    def __init__(self):
        self._cols = {k: np.array(v, np.float32) / sum(v) for k, v in COLOR_RGB.items()}

    def _colour_at(self, img, r, c, robot_rc, yaw):
        rr, rc = robot_rc
        cx, cy = (rc + 0.5) * PX, (rr + 0.5) * PX
        M = cv2.getRotationMatrix2D((cx, cy), math.degrees(yaw) + 90.0, 2.0 / PX)
        M[0, 2] += IMG / 2 - cx
        M[1, 2] += IMG / 2 - cy
        u, v = M @ np.array([c * PX, r * PX, 1.0])
        best, sat = None, -1
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                x, y = int(round(u + du)), int(round(v + dv))
                if 0 <= x < IMG and 0 <= y < IMG:
                    p = img[y, x].astype(np.float32)
                    s = p.max() - p.min()
                    if s > sat:
                        best, sat = p, s
        if best is None or sat < 25:
            return None  # not visible
        chrom = best / max(best.sum(), 1)
        return min(self._cols, key=lambda k: np.abs(self._cols[k] - chrom).sum())

    def act(self, obs):
        text = obs["instruction"].lower()
        cls = _parse_class(text)
        if cls is None:
            return STOP
        color = next((c for c in COLORS if re.search(rf"\b{c}\b", text)), None)
        rel = None
        for lm, words in LANDMARK_WORDS["train"].items():
            if any(re.search(rf"\b{w}\b", text) for w in words):
                rel = lm
        avoid = [h for h, ws in HAZ_WORDS["train"].items() if any(w in text for w in ws)]
        sem = obs["semmap"]
        cands = instances(sem, cls)
        if color:
            keep = []
            for r, c, _ in cands:
                col = self._colour_at(obs["image"], r, c, obs["_robot_rc"], obs["state"][2])
                if col is None or col == color:
                    keep.append((r, c, col is not None))
            cands = keep
        else:
            cands = [(r, c, True) for r, c, _ in cands]
        if rel:
            lm_cls = "stairs" if rel == "stairs" else "trees"
            anchors = [(a[0], a[1]) for a in instances(sem, lm_cls, 3)]
            if anchors:
                cands = sorted(cands, key=lambda k: min(math.hypot(k[0] - a[0], k[1] - a[1]) for a in anchors))[:1]
        if not cands:
            return STOP
        rr, rc = obs["_robot_rc"]
        cands = sorted(cands, key=lambda k: (not k[2], math.hypot(k[0] - rr, k[1] - rc)))
        a = go_to(cands[0][0], cands[0][1], obs["_robot_rc"])
        a["avoid"] = avoid
        return a
