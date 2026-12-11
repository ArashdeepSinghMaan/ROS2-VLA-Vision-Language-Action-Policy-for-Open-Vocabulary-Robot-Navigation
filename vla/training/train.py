"""Train the VLA policy.

    python vla/training/train.py --config configs/training.yaml --name full
    python vla/training/train.py --config configs/training.yaml --name no_map --no-map
"""
import argparse
import json
import os
import sys
import time

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vla.models.language_encoder import Tokenizer  # noqa: E402
from vla.models.lora import apply_lora  # noqa: E402
from vla.models.vla_policy import VLAPolicy  # noqa: E402
from vla.sim.language import training_vocabulary  # noqa: E402
from vla.sim.world import NUM_CLASSES  # noqa: E402
from vla.training.dataset import VLADataset  # noqa: E402
from vla.training.losses import vla_loss  # noqa: E402
from vla.training.metrics import evaluate_open_loop  # noqa: E402


def build_model(cfg, vocab_size, flags):
    m = cfg["model"]
    return VLAPolicy(vocab_size, d=m["d"], layers=m["layers"], heads=m["heads"], ffn=m["ffn"], **flags)


def load_policy(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tok = Tokenizer(ck["vocab"])
    model = build_model(ck["config"], len(tok.itos), ck["flags"])
    if ck.get("lora"):
        apply_lora(model.backbone, r=ck["lora"]["r"], alpha=ck["lora"]["alpha"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, tok, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/training.yaml")
    ap.add_argument("--name", default="full")
    ap.add_argument("--no-image", action="store_true")
    ap.add_argument("--no-language", action="store_true")
    ap.add_argument("--no-state", action="store_true")
    ap.add_argument("--no-map", action="store_true")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--train", help="override train split path")
    ap.add_argument("--init", help="initialise from checkpoint (for adaptation runs)")
    ap.add_argument("--adapt", choices=["full", "lora", "frozen"], help="adaptation mode with --init")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    tc = cfg["training"]
    torch.manual_seed(tc["seed"])
    torch.set_num_threads(tc.get("threads", 2))
    flags = dict(use_image=not a.no_image, use_language=not a.no_language,
                 use_state=not a.no_state, use_map=not a.no_map)
    tok = Tokenizer(training_vocabulary())
    lora_cfg = None
    if a.init:
        model, tok, ck0 = load_policy(a.init)
        flags = ck0["flags"]
        if a.adapt in ("lora", "frozen"):
            for p in model.parameters():
                p.requires_grad = False
            for p in model.head.parameters():
                p.requires_grad = True
            if a.adapt == "lora":
                lora_cfg = {"r": cfg["lora"]["r"], "alpha": cfg["lora"]["alpha"]}
                apply_lora(model.backbone, r=lora_cfg["r"], alpha=lora_cfg["alpha"])
    else:
        model = build_model(cfg, len(tok.itos), flags)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[{a.name}] params={total_params:,} trainable={model.trainable_parameters():,} flags={flags}")

    data = cfg["data"]
    train = VLADataset(a.train or data["train"], tok)
    val = VLADataset(data["val"], tok)
    epochs = a.epochs or tc["epochs"]
    bs = tc["batch_size"]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=tc["learning_rate"], weight_decay=tc["weight_decay"])
    steps = epochs * (len(train) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, tc["learning_rate"], total_steps=steps, pct_start=0.1)
    out_dir = os.path.join(cfg["output_dir"], a.name)
    os.makedirs(out_dir, exist_ok=True)
    log, best, t0 = [], -1, time.time()
    g = torch.Generator().manual_seed(tc["seed"])
    map_noise = tc.get("map_noise_aug", 0.0)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(train), generator=g)
        tot = 0.0
        for i in range(len(train) // bs):
            idx = perm[i * bs:(i + 1) * bs]
            b = {k: getattr(train, k)[idx] for k in
                 ("image", "ids", "tri", "state", "semmap", "action", "target", "avoid", "goal_cell")}
            if map_noise and train.semmap_clean is not None:  # fresh segmentation noise every batch
                sem = train.semmap_clean[idx].clone()
                flip = torch.rand(sem.shape, generator=g) < map_noise
                sem[flip] = torch.randint(0, NUM_CLASSES, (int(flip.sum()),), generator=g, dtype=sem.dtype)
                b["semmap"] = sem
            out = model(b["image"], b["ids"], b["tri"], b["state"], b["semmap"])
            loss, parts = vla_loss(out, b, **cfg.get("loss", {}))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        m = evaluate_open_loop(model, val)
        rec = {"epoch": ep + 1, "train_loss": tot / (len(train) // bs), **{k: v for k, v in m.items() if k != "per_task_grounding"},
               "elapsed_s": round(time.time() - t0, 1)}
        log.append(rec)
        print(json.dumps(rec), flush=True)
        ck = {"state_dict": model.state_dict(), "config": cfg, "flags": flags, "vocab": tok.itos[2:],
              "lora": lora_cfg, "epoch": ep + 1, "val": m}
        if m["grounding_acc"] > best:
            best = m["grounding_acc"]
            torch.save(ck, os.path.join(out_dir, "best.pt"))
    json.dump(log, open(os.path.join(out_dir, "train_log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
