"""Template + paraphrase instruction generator with held-out language splits.

Splits
------
train          : templates/synonyms used for training
unseen_phrasing: held-out verbs, relation and avoidance phrasings (seen nouns)
unseen_vocab   : held-out synonyms for objects / landmarks / hazards (seen phrasing)
"""
from __future__ import annotations

VERBS = {
    "train": ["go to the", "move to the", "navigate to the", "drive to the", "find the",
              "reach the", "move toward the"],
    "unseen_phrasing": ["head over to the", "make your way to the", "proceed toward the",
                        "could you get to the", "approach the"],
}
OBJ_WORDS = {
    "train": {"container": ["container"], "box": ["box"], "truck": ["truck", "vehicle"],
              "sign": ["sign"]},
    "unseen_vocab": {"container": ["bin"], "box": ["carton"], "truck": ["lorry"],
                     "sign": ["signboard"]},
}
LANDMARK_WORDS = {
    "train": {"stairs": ["stairs"], "tree": ["tree"]},
    "unseen_vocab": {"stairs": ["staircase"], "tree": ["oak"]},
}
REL = {
    "train": ["near the", "next to the", "beside the"],
    "unseen_phrasing": ["close to the", "right by the"],
}
HAZ_WORDS = {
    "train": {"mud": ["mud", "muddy area"], "puddle": ["puddle", "water"],
              "rubble": ["rubble", "debris"]},
    "unseen_vocab": {"mud": ["sludge"], "puddle": ["pool"], "rubble": ["wreckage"]},
}
AVOID = {
    "train": ["while avoiding the", "without crossing the", "and avoid the"],
    "unseen_phrasing": ["but stay clear of the", "keeping off the"],
}


def _pick(rng, xs):
    return xs[int(rng.integers(len(xs)))]


def make_instruction(scene, rng, split="train") -> str:
    vs = "unseen_phrasing" if split == "unseen_phrasing" else "train"
    ns = "unseen_vocab" if split == "unseen_vocab" else "train"
    verb = _pick(rng, VERBS[vs])
    if scene.task == "STOP":
        color, cls = scene.absent_desc
        desc = f"{color} {_pick(rng, OBJ_WORDS[ns][cls])}"
    else:
        t = scene.target
        noun = _pick(rng, OBJ_WORDS[ns][t.cls])
        if scene.task == "A_object":
            desc = noun if rng.random() < 0.6 else f"{t.color} {noun}"
        else:
            desc = f"{t.color} {noun}"
        if scene.relation:
            desc += f" {_pick(rng, REL[vs])} {_pick(rng, LANDMARK_WORDS[ns][scene.relation])}"
    text = f"{verb} {desc}"
    if scene.avoid:
        h = scene.avoid[0]
        text += f" {_pick(rng, AVOID[vs])} {_pick(rng, HAZ_WORDS[ns][h])}"
    if rng.random() < 0.5:
        text = text[0].upper() + text[1:] + "."
    return text


def training_vocabulary():
    words = set()
    for group in (VERBS["train"], REL["train"], AVOID["train"]):
        for p in group:
            words.update(p.lower().split())
    for d in (OBJ_WORDS["train"], LANDMARK_WORDS["train"], HAZ_WORDS["train"]):
        for vs in d.values():
            for v in vs:
                words.update(v.split())
    from .world import COLORS
    words.update(COLORS)
    return sorted(words)
