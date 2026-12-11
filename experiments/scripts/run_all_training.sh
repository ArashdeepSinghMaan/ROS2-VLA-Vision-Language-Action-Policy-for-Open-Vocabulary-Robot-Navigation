#!/usr/bin/env bash
# Trains every configuration used in the results tables (CPU, ~1.5-2 h total on 2 cores).
set -e
cd "$(dirname "$0")/../.."
T="python3 vla/training/train.py --config configs/training.yaml"
$T --name full                                   > experiments/logs/full.log 2>&1
$T --name rgb_lang       --no-state --no-map     > experiments/logs/rgb_lang.log 2>&1
$T --name rgb_lang_state --no-map                > experiments/logs/rgb_lang_state.log 2>&1
$T --name rgb_lang_map   --no-state              > experiments/logs/rgb_lang_map.log 2>&1
$T --name no_language    --no-language           > experiments/logs/no_language.log 2>&1
# Parameter-efficient adaptation study (Ablation D proxy):
python3 - <<'PY'
import numpy as np
d = dict(np.load("dataset/train.npz"))
keep = ~np.isin(d["task"], [3, 4])           # drop D_terrain, E_multi
np.savez("dataset/train_source.npz", **{k: v[keep] for k, v in d.items()})
PY
$T --name source_pretrain --train dataset/train_source.npz > experiments/logs/source_pretrain.log 2>&1
for m in frozen lora full; do
  $T --name adapt_$m --init checkpoints/source_pretrain/best.pt --adapt $m --epochs 3 > experiments/logs/adapt_$m.log 2>&1
done
echo ALL_DONE > experiments/logs/DONE
