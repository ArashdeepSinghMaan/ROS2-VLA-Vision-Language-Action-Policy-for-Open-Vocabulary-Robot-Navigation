"""Open-loop (single-step) metrics on a held-out split."""
import torch

from ..sim.world import TASKS

GROUND_RADIUS = 0.75  # m: half of the minimum object separation (1.5 m)


@torch.no_grad()
def evaluate_open_loop(model, ds, batch_size=256):
    model.eval()
    n = len(ds)
    res = {"act_correct": 0, "ground_correct": 0, "n": n, "go": 0, "werr": 0.0,
           "avoid_exact": 0, "per_task": {t: [0, 0] for t in TASKS}}
    for s in range(0, n, batch_size):
        sl = slice(s, s + batch_size)
        out = model(ds.image[sl], ds.ids[sl], ds.tri[sl], ds.state[sl], ds.semmap[sl])
        act = out["action_logits"].argmax(1)
        gt = ds.action[sl]
        err = (out["xy"] - ds.target[sl, :2]).norm(dim=1)
        avoid_ok = ((out["avoid_logits"] > 0).float() == ds.avoid[sl]).all(1)
        go = gt == 0
        correct = torch.where(go, (act == 0) & (err < GROUND_RADIUS), act == 1)
        res["act_correct"] += int((act == gt).sum())
        res["ground_correct"] += int(correct.sum())
        res["go"] += int(go.sum())
        res["werr"] += float(err[go].sum())
        res["avoid_exact"] += int(avoid_ok.sum())
        for t, c in zip(ds.task[sl].tolist(), correct.tolist()):
            res["per_task"][TASKS[t]][0] += int(c)
            res["per_task"][TASKS[t]][1] += 1
    return {
        "action_acc": res["act_correct"] / n,
        "grounding_acc": res["ground_correct"] / n,
        "waypoint_error_m": res["werr"] / max(res["go"], 1),
        "avoid_exact_acc": res["avoid_exact"] / n,
        "per_task_grounding": {k: v[0] / max(v[1], 1) for k, v in res["per_task"].items()},
    }
