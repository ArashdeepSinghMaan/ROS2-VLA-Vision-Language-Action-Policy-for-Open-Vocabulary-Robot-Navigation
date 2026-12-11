# 39. Results

> **What these numbers are:** every number below was measured in the **VLA-Lite** benchmark that ships in
> this repository (`vla/sim/`). It is a fast 2D semantic-terrain simulator built as a stand-in for the Gazebo
> Harmonic world, which was not available in the environment used for these runs.
> The policy is a **~0.38 M-parameter transformer trained from scratch** on CPU, not a LoRA-tuned pretrained VLM,
> because model hubs were not reachable there. **Gazebo, real-robot and Jetson numbers have not been measured yet.**
> Reproduce: `bash experiments/scripts/run_all_training.sh && python evaluation/benchmark.py` (raw data:
> `experiments/results/results.json`).

### Benchmark setup

| Item | Value |
|---|---|
| World | 8 m × 8 m, 0.25 m cells; 11 terrain classes + 4 object classes × 4 colours; stairs, trees, bushes, trenches, hazard patches |
| Observation | 96×96 robot-centred heading-aligned RGB (lighting / tint / noise randomized), 32×32 semantic map with **3 % per-cell label noise**, state `[x, y, yaw, v, ω]` |
| Navigation | Safety validator → A* on the *perceived* semantic costmap (Nav2 stand-in), predicted avoid-classes made lethal; re-decide every 6 cells (closed loop) |
| Training data | 20 000 expert scenes → 40 000 samples (start + mid-trajectory poses); 8 epochs, ~14 min / model on 2 CPU cores |
| Test | **300 closed-loop episodes** (50 per task A–E + STOP) on unseen scenes, identical for every agent |
| Strict success | ends ≤ 0.75 m from the correct object **and** no collision **and** no forbidden-terrain contact (STOP episodes: issues STOP) |
| Collision | entering a true obstacle cell that the noisy semantic map labelled free |

## Navigation Benchmark

| Model | Success Rate | Grounding | Collision Rate | Constraint violation (D, E) | Waypoint Error | Avg. Policy Latency |
| ----- | -----------: | --------: | -------------: | --------------------------: | -------------: | ------------------: |
| Nav2 (oracle goal coordinates) | 72.3 % ± 5.1 | 100 % | 3.0 % | 74 % | 0.00 m | – |
| Detector + Nav2 | 38.7 % ± 5.5 | 58.0 % | 5.7 % | 64 % | 1.66 m | 0.07 ms |
| Rule parser + perception + Nav2 † | **95.7 % ± 2.3** | **97.3 %** | 4.0 % | 1 % | 0.04 m | 0.19 ms |
| VLA (RGB + Lang + State) | 82.7 % ± 4.3 | 89.3 % | 6.3 % | 0 % | 0.53 m | 3.2 ms |
| **VLA + Semantic Map (full)** | **92.0 % ± 3.1** | **95.0 %** | 3.7 % | **0 %** | 0.21 m | 4.2 ms |

± is the 95 % binomial confidence interval. Latency: mean `agent.act()` time in closed loop, PyTorch FP32, 2 vCPU.
† The README's "VLM + Nav2" baseline needs a pretrained VLM. It is replaced by a hand-engineered modular pipeline:
a regex parser over the training vocabulary, semantic-map instances, colour read from the camera image, and a geometric relation check.
It is a strong upper reference on in-distribution language (see generalization below).

Success by task (`experiments/results/success_by_task.png`):

| Model | A object | B attribute | C spatial | D terrain | E multi | STOP |
|---|---:|---:|---:|---:|---:|---:|
| Nav2 (oracle goal) | 100 | 94 | 90 | 20 | 30 | 100 |
| Detector + Nav2 | 98 | 42 | 28 | 10 | 0 | 54 |
| Rule parser + perception + Nav2 † | 98 | 92 | 94 | 96 | 94 | 100 |
| VLA + Semantic Map (full) | 94 | 84 | 86 | 92 | 96 | 100 |

![Success by task](success_by_task.png)

**Key observations**

* Knowing the goal is not enough: the oracle-goal planner violates the language constraint in 74 % of
  D/E episodes, because "avoid the mud" never reaches it. The VLA's avoid-class output is injected into the costmap and
  gives **0 % violations**.
* Keyword detection without attributes or relations fails as soon as there are distractors (B: 42 %, C: 28 %).
* The full VLA is within the confidence interval of the hand-built pipeline on seen language (92.0 ± 3.1 vs 95.7 ± 2.3)
  while learning grounding, relations, constraints and STOP end-to-end from demonstrations.

![Demo episode](../../assets/demo_episode.png)

*Same scene, same instruction. Left: model trained without terrain-constraint data. Right: full VLA. Cross: first
predicted waypoint. Green box: correct target.*

---

## Ablation Study

Closed-loop, 300 episodes each:

| Configuration | Success | Grounding | Collision | Open-loop grounding (test) |
| ------------- | ------: | --------: | --------: | -------------------------: |
| RGB + Language | 17.7 % | 35.0 % | 0.0 % | 9.5 % |
| RGB + State (no language) | 44.3 % | 53.7 % | 6.7 % | 55.5 % |
| RGB + Language + State | 82.7 % | 89.3 % | 6.3 % | 87.3 % |
| RGB + Language + Semantic Map | 74.3 % | 76.0 % | 1.0 % | 74.2 % |
| **Full Model** | **92.0 %** | **95.0 %** | 3.7 % | **97.2 %** |

* **Robot state is essential (Ablation C):** without the pose, a robot-centred image cannot be placed in world coordinates.
  RGB + Language only reaches the right object in ~4 % of A–E episodes; its 17.7 % comes almost entirely from STOP.
  With the pose, the image is lifted into the world grid (BEV warp), and RGB + Lang + State reaches 82.7 %.
* **The semantic map adds +9.3 points (Ablation A)**, mainly on spatial relations (C: 62 → 86 %) and multi-condition
  instructions (E: 78 → 96 %), and halves waypoint error (0.53 → 0.21 m).
* **Language (Ablation B):** without the instruction, success drops to 44.3 %. The model can still exploit scene
  priors, such as single-object D scenes.
* Ablation E (waypoint vs. direct velocity prediction) has **not been run yet**.

### Parameter-efficient adaptation (Ablation D proxy)

A source model was trained on tasks A, B, C and STOP (no terrain constraints), then adapted for 3 epochs on the full mix:

| Adaptation | Trainable params | Success (all) | Success D+E | Success A–C+STOP | Violation (D, E) |
|---|---:|---:|---:|---:|---:|
| None (source model) | 0 | 66.3 % | 18 % | 90.5 % | 61 % |
| Frozen backbone, heads only | 21.5 k (5.6 %) | 64.7 % | 14 % | 90.0 % | 77 % |
| **LoRA r = 8 + heads** | **43.0 k (11 %)** | **86.7 %** | **79 %** | 90.5 % | 11 % |
| Full fine-tune | 382.7 k (100 %) | 90.0 % | 90 % | 90.0 % | 1 % |

LoRA recovers most of the full fine-tune gain (79 % vs 90 % on the new tasks) while training 11 % of the parameters,
and keeps source-task performance. This adapts a *from-scratch* backbone. It shows the mechanism works but is not
yet the pretrained-VLM experiment from Q3. In frozen / LoRA mode the encoders, including the word embeddings of the
new avoidance words, stay frozen.

---

## Generalization (Task F + domain randomization)

| Agent | Seen | Unseen phrasing | Unseen vocabulary | Unseen lighting |
|---|---:|---:|---:|---:|
| VLA + Semantic Map (full) | 92.0 % | 83.7 % | **37.3 %** | 88.0 % |
| Rule parser + perception + Nav2 † | 95.7 % | 95.7 % | 16.7 % | 95.0 % |
| Detector + Nav2 | 38.7 % | 38.7 % | 16.7 % | 38.7 % |

* *Unseen phrasing:* held-out verbs, relation and avoidance templates ("make your way to", "right by the",
  "but stay clear of the"). *Unseen vocabulary:* held-out nouns (bin, carton, lorry, signboard, staircase, oak, sludge,
  pool, wreckage). *Unseen lighting:* gain 0.35–0.55 with ±20 % colour tint (train: 0.75–1.15).
* The rule parser does not care about phrasing but collapses on new nouns (16.7 % = STOP episodes only). The VLA degrades
  more gracefully (37.3 %) because its char-trigram word features partially transfer, e.g. *staircase* ↔ *stairs*.
* **Open-vocabulary grounding is the main open problem.** A model trained from scratch on 20 template nouns cannot map
  *lorry* → truck. This is exactly what the planned pretrained VLM backbone (Phase 3) is for.

![Generalization](generalization.png)

---

## Failure Analysis (full VLA, 24 failed episodes of 300)

| Failure mode (README §30) | Episodes |
|---|---:|
| Collision caused by semantic-segmentation error (obstacle labelled free) | 11 |
| Incorrect object grounding | 7 |
| False STOP (target judged absent) | 4 |
| Did not reach goal (replan / timeout) | 2 |
| Terrain-constraint violation | 0 |

Example (`python vla/inference/inference.py --task E_multi --seed 3`):

```text
Instruction: reach the red vehicle next to the tree without crossing the muddy area
Predicted:   GO_TO  x = 2.26  y = 1.51   avoid = [mud]   confidence = 0.61
Ground truth: red truck at x = 2.75, y = 3.50
Root cause:  relation grounding. The waypoint lands 2.0 m away, between the tree and the wrong object.
Note:        confidence 0.61 vs ≈1.00 on correct predictions, so a confidence gate in the safety layer would catch it.
```

Collisions are the largest category, and they come from perception, not the policy: the oracle-goal and rule-based agents show
the same 3–4 % collision rate under the same map noise. On the robot, Nav2's LiDAR obstacle layer addresses this.

---

## Previous iteration (kept for transparency)

The first full-model run used 4 000 training scenes (16 000 samples, 12 epochs). It reached train loss 0.01 but only
**54.0 % open-loop test grounding** (60 % val), which is scene memorization. Increasing scene diversity to 20 000 scenes,
re-sampling map noise per batch and adding dropout raised it to **97.2 %**. An earlier architecture, whose waypoint queries
carried only positional information, did not learn at all (goal loss stuck at ln 64). Fusing map + world-warped image
features into the queries fixed it.

---

# 40. Jetson Benchmark

| Platform | Runtime | Precision | FPS | Latency (mean / p95) | Model size |
| -------- | ------- | --------- | --: | ------------------: | ---------: |
| Cloud VM, 2 vCPU x86-64, no GPU | PyTorch 2.x eager | FP32 | ~274 | 3.65 / 4.20 ms | 1.6 MB |
| Cloud VM, 2 vCPU x86-64, no GPU | ONNX Runtime 1.x | FP32 | ~459 | 2.18 / 2.59 ms | 1.6 MB |
| Desktop GPU | TensorRT | FP16 | TBD | TBD | |
| Jetson Orin | TensorRT | FP16 | TBD | TBD | |
| Jetson Orin | TensorRT | INT8 | TBD | TBD | |

* ONNX export (LoRA merged) matches PyTorch to a maximum absolute difference of **5.7 × 10⁻⁶**.
* **End-to-end decision latency** (render observation → policy → safety check → A* plan) on the same CPU:
  **7.1 ms mean / 10.6 ms p95** (policy 4.1 ms, planning 2.2 ms, observation 0.8 ms).
* FPS = 1000 / mean latency at batch 1. Jetson rows need the hardware: `deployment/build_engine.sh` is ready but has not been run.
