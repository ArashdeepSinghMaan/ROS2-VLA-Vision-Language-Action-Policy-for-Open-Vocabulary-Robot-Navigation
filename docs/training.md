# Training

```bash
python dataset_tools/collect.py --out dataset --train-scenes 20000
python vla/training/train.py --config configs/training.yaml --name full
bash experiments/scripts/run_all_training.sh   # every configuration in the results tables
```

Loss: `L = CE(action) + [CE(goal cell) + 2 * SmoothL1(offset) + 0.5 * (1 - cos(yaw err))]_GO_TO + BCE(avoid)`.
AdamW, lr 1e-3 one-cycle, batch 64, 8 epochs, dropout 0.1, per-batch map-noise resampling, seed 42,
CPU (2 threads): ~105 s / epoch (~14 min per model).
Checkpoint selection on val grounding accuracy.

Adaptation study (`--init ... --adapt {frozen,lora,full}`): a source model is trained on tasks
A, B, C and STOP only, then adapted for 3 epochs on the full task mix (adds terrain constraints).
`lora` freezes the backbone and trains rank-8 adapters on q/k/v/o/fc1/fc2 + the action head.
