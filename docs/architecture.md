# Architecture

```
I_t (96x96 RGB, robot-centred) --warp with pose S_t--> world RGB (64x64) --CNN--> 8x8 tokens --+
M_t (32x32 semantic grid) --one-hot CNN--> 8x8 tokens ---------------------------------------+--> 64 world query tokens
L_t --word + char-trigram embeddings--> <=20 tokens                                            |
S_t = [x, y, yaw, v, w] --MLP--> 1 token                                                       |
[CLS] -------------------------------------------------------------------------------------- -+
                       Transformer encoder (3 layers, d=64, 4 heads; LoRA-addressable q/k/v/o/fc1/fc2)
CLS  -> action type (GO_TO / STOP), avoid-classes (multi-label over mud, puddle, rubble, grass, gravel)
query tokens -> goal-cell logits (64) + sub-cell offset  => waypoint (x, y);  CLS + attention-pooled queries -> yaw
```

* Waypoint head: DETR-style classification over 1 m world cells + offset regression. A first
  version with queries carrying only positional information did not learn (goal loss stayed at
  ln 64 for 3 epochs); adding the semantic-map and world-warped image features to the queries
  fixed it.
* Terrain constraints are part of the action: the predicted avoid-classes are injected into the
  planner costmap as lethal cells (`vla/sim/planner.py`, `/vla/avoid_classes` on the robot).
* Without the state modality the pose is unknown, so the image enters as 36 egocentric tokens and
  the world mapping must be learned implicitly (this is what the "w/o state" ablation measures).

Runtime loop (`evaluation/closed_loop.py`, mirrored by `vla_ros` + `vla_navigation`):
Observe -> VLA -> SafetyValidator -> planner -> execute <= 6 cells -> re-observe.
