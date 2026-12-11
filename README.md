# ROS2-VLA-Vision-Language-Action-Policy-for-Open-Vocabulary-Robot-Navigation
# ROS2-VLA-Navigation

## Language-Conditioned Vision-Language-Action Navigation for Autonomous Ground Robots

> **An embodied AI framework that connects vision-language foundation models with ROS 2 navigation, semantic terrain perception, and robot action execution.**

[![ROS 2](https://img.shields.io/badge/ROS_2-Humble-blue)](https://docs.ros.org/en/humble/)
[![Python](https://img.shields.io/badge/Python-3.10+-yellow)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)](https://pytorch.org/)
[![Gazebo](https://img.shields.io/badge/Gazebo-Harmonic-orange)](https://gazebosim.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.x-green)](https://developer.nvidia.com/cuda-toolkit)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> **Status (Dec 2026):** the full pipeline (dataset → VLA training → closed-loop navigation → baselines / ablations →
> ONNX export) is implemented and benchmarked in the bundled **VLA-Lite** simulator. The full model reaches **92.0 % strict
> closed-loop success** (300 episodes) vs 38.7 % for detector + Nav2, with **0 % terrain-constraint violations**.
> ROS 2 / Gazebo / Jetson integration code is written but not yet run. See [§39 Results](#39-results).

---

## Overview

Autonomous robots traditionally separate **perception, planning, and control** into independent modules. While this architecture is robust, it makes it difficult for robots to understand natural-language instructions such as:

> "Go to the red container near the stairs while avoiding the muddy area."

This project explores a **Vision-Language-Action (VLA)** architecture that enables an autonomous ground robot to interpret natural-language instructions, ground them in its visual environment, reason over semantic terrain information, and generate navigation actions.

The system combines:

* Vision-language foundation models
* Parameter-efficient fine-tuning
* RGB/RGB-D perception
* Semantic terrain segmentation
* Semantic mapping
* Robot state estimation
* ROS 2
* Nav2
* Gazebo simulation
* NVIDIA Jetson edge deployment

The long-term objective is to build a complete embodied AI loop:

```text
          Natural Language
                 │
                 ▼
        ┌─────────────────┐
        │ Vision-Language │
        │    Foundation   │
        │      Model      │
        └────────┬────────┘
                 │
       Grounded Robot Action
                 │
                 ▼
        ┌─────────────────┐
        │ Semantic World  │
        │ Representation  │
        └────────┬────────┘
                 │
                 ▼
              ROS 2
                 │
                 ▼
              Nav2
                 │
                 ▼
              Robot
                 │
                 ▼
          New Observation
                 │
                 └──────────────► VLA
```

---

# 1. Motivation

Large Vision-Language Models have demonstrated strong capabilities in visual understanding and language grounding.

However, a robot must go beyond answering:

> "What is in this image?"

It must answer:

> "Given what I see and what the user asked me to do, what should I do next?"

This creates the transition:

```text
Vision-Language Model
          │
          ▼
    Understanding
          │
          ▼
Vision-Language-Action Model
          │
          ▼
       Action
```

This project investigates that transition in the context of autonomous mobile robots.

The robot should be able to understand commands such as:

```text
"Go to the red container."

"Move to the blue box beside the stairs."

"Find the safest path to the vehicle."

"Go to the grass area without crossing the puddle."

"Navigate to the container near the tree."

"Reach the truck while avoiding rubble."
```

The system therefore combines **language grounding, visual perception, semantic reasoning, and robotic navigation**.

---

# 2. Project Objectives

The project has six primary objectives.

### Objective 1 — Language Grounding

Convert natural-language instructions into an actionable navigation objective.

```text
"Go to the red container"
              │
              ▼
       Target = container
       Attribute = red
```

---

### Objective 2 — Visual Grounding

Identify the requested object or terrain region in the robot's current observation.

```text
RGB Image
   │
   ▼
Vision Encoder
   │
   ▼
Visual Features
   │
   ▼
Target Grounding
```

---

### Objective 3 — Semantic Terrain Understanding

Use semantic perception to distinguish between terrain types.

Example classes:

```text
road
grass
dirt
mud
gravel
rubble
puddle
trench
stairs
bushes
trees
floor
```

The semantic representation can then be used for navigation reasoning.

---

### Objective 4 — Action Prediction

Generate an actionable robot command.

The initial action space is waypoint-based:

```text
Action =
{
    target_x,
    target_y,
    target_yaw,
    action_type
}
```

Example:

```text
GO_TO
x = 7.2
y = 5.1
yaw = 1.57
```

---

### Objective 5 — ROS 2 Integration

Connect the foundation-model policy with a real robotics software stack.

```text
VLA
 │
 ▼
ROS 2 Action Interface
 │
 ▼
Nav2
 │
 ├── Global Planner
 ├── Local Controller
 └── Costmaps
 │
 ▼
Robot
```

---

### Objective 6 — Edge Deployment

Optimize the perception and policy pipeline for NVIDIA Jetson hardware.

Target platform:

```text
NVIDIA Jetson Orin
```

The deployment pipeline is intended to support:

```text
PyTorch
   ↓
ONNX
   ↓
TensorRT
   ↓
Jetson
```

---

# 3. System Architecture

## High-Level Architecture

```text
                         USER
                          │
                          │
              "Go to the red container"
                          │
                          ▼
                ┌───────────────────┐
                │ Language Encoder  │
                └─────────┬─────────┘
                          │
                          │
RGB ───────────────► Vision Encoder
                          │
                          │
Robot State ───────► State Encoder
                          │
                          │
Semantic Map ──────► Map Encoder
                          │
                          ▼
                ┌───────────────────┐
                │ Multimodal / VLA  │
                │     Backbone      │
                └─────────┬─────────┘
                          │
                          ▼
                   Action Head
                          │
                          ▼
              ┌─────────────────────┐
              │ Action / Waypoint   │
              │     Prediction      │
              └──────────┬──────────┘
                         │
                         ▼
                     ROS 2
                         │
                         ▼
                      Nav2
                         │
                         ▼
                      Robot
                         │
                         ▼
                  New Observation
                         │
                         └──────────► VLA
```

---

# 4. Multimodal Input Representation

The VLA policy receives multiple information sources.

## 4.1 RGB Observation

The camera provides the primary visual observation.

```text
I_t ∈ R^(H × W × 3)
```

The image is processed using a pretrained vision encoder.

---

## 4.2 Language Instruction

The user provides a natural-language command:

```text
L_t = "Go to the red container near the stairs."
```

The language encoder produces a semantic representation:

```text
E_language = f_language(L_t)
```

---

## 4.3 Robot State

The robot state can contain:

```text
x
y
yaw
linear velocity
angular velocity
```

represented as:

```text
s_t = [x, y, θ, v, ω]
```

Additional sensor information can be incorporated later.

---

## 4.4 Semantic Terrain Representation

The perception pipeline generates semantic terrain information.

```text
RGB
 │
 ▼
YOLO11-Seg
 │
 ▼
Semantic Masks
 │
 ▼
Projection
 │
 ▼
Semantic Grid Map
```

The semantic map can encode information such as:

```text
Class       Traversability

road        high
grass       medium/high
dirt        medium
gravel      medium
mud         low
puddle      obstacle
trench      obstacle
rubble      low
stairs      special
```

This allows the VLA system to reason not only about objects, but also about the environment's traversability.

---

# 5. Semantic Perception Pipeline

The project reuses a semantic perception architecture based on instance/semantic segmentation.

```text
Camera
  │
  ▼
YOLO11-Seg
  │
  ├──────────────► Object / Terrain Masks
  │
  ▼
Depth / Geometry
  │
  ▼
Camera-to-Map Projection
  │
  ▼
Semantic Grid Map
```

The semantic perception module can provide:

* terrain classes
* object locations
* confidence
* segmentation masks
* spatial coordinates

Example:

```text
RGB Image

       ┌─────────────┐
       │  Container  │
       │             │
       └─────────────┘
              │
              ▼
        3D / Map Position

        x = 7.2 m
        y = 5.1 m
```

---

# 6. Vision-Language-Action Model

## 6.1 Concept

The VLA model maps multimodal observations to robot actions:

```text
(I_t, L_t, S_t, M_t)
          │
          ▼
       VLA πθ
          │
          ▼
         A_t
```

where:

* `I_t` = image observation
* `L_t` = language instruction
* `S_t` = robot state
* `M_t` = semantic map
* `A_t` = predicted action

Formally:

```text
A_t = πθ(I_t, L_t, S_t, M_t)
```

---

# 7. Initial Action Space

The first implementation uses a discrete + continuous action representation.

```text
Action Type:

GO_TO
STOP
REPLAN
RECOVER
```

For `GO_TO`:

```text
a_t = [x_target, y_target, yaw_target]
```

Example:

```json
{
    "action": "GO_TO",
    "x": 7.2,
    "y": 5.1,
    "yaw": 1.57
}
```

This action is converted into a ROS 2 navigation goal.

---

# 8. Why Waypoint Prediction?

Directly predicting low-level velocity commands:

```text
v
ω
```

creates a difficult learning problem because the policy must learn both:

1. high-level task reasoning
2. low-level control

Instead, this project initially separates the responsibilities:

```text
VLA
 │
 │ High-level action
 ▼
Waypoint
 │
 ▼
Nav2
 │
 │ Planning + Control
 ▼
Robot
```

This provides a cleaner interface between foundation models and classical robotics.

A later version can investigate direct action prediction.

---

# 9. Model Training Strategy

The project uses **parameter-efficient fine-tuning** rather than training a foundation model from scratch.

Target workflow:

```text
Pretrained VLM
      │
      ▼
Freeze Backbone
      │
      ▼
Add Action Head
      │
      ▼
LoRA / PEFT
      │
      ▼
Robot Demonstrations
      │
      ▼
Fine-Tuned VLA
```

This significantly reduces training requirements compared with full-model training.

---

# 10. Dataset

A trajectory consists of multimodal observations paired with demonstrated actions.

Each sample contains:

```text
Image
Language instruction
Robot state
Semantic representation
Target action
```

Example:

```json
{
    "image": "frames/episode_0042/frame_00125.jpg",

    "instruction":
        "Go to the red container near the stairs.",

    "robot_state": {
        "x": 2.1,
        "y": 3.4,
        "yaw": 0.8,
        "linear_velocity": 0.2,
        "angular_velocity": 0.0
    },

    "target": {
        "x": 7.2,
        "y": 5.1,
        "yaw": 1.57
    }
}
```

---

# 11. Demonstration Generation

Training trajectories can initially be generated in simulation.

```text
Gazebo
  │
  ▼
Randomized Environment
  │
  ▼
Nav2 / Expert Planner
  │
  ▼
Successful Trajectory
  │
  ├── RGB frames
  ├── depth
  ├── robot pose
  ├── semantic information
  └── navigation goal
          │
          ▼
       Dataset
```

This provides expert demonstrations for imitation learning.

---

# 12. Language Instruction Generation

Multiple natural-language instructions can describe the same navigation objective.

For example, the same target can produce:

```text
"Go to the red container."

"Move toward the red container."

"Navigate to the red box."

"Find the red container."

"Reach the red container near the wall."
```

This prevents the model from simply memorizing fixed command templates.

---

# 13. Dataset Structure

Recommended structure:

```text
dataset/
│
├── train/
│   ├── episode_000001/
│   │   ├── frames/
│   │   ├── depth/
│   │   ├── semantic/
│   │   ├── robot_state.json
│   │   └── trajectory.json
│   │
│   ├── episode_000002/
│   └── ...
│
├── val/
│
├── test/
│
└── metadata/
    ├── classes.yaml
    ├── instructions.json
    └── dataset_statistics.json
```

---

# 14. Data Augmentation

To improve robustness, the dataset can include:

### Visual augmentation

* brightness variation
* contrast variation
* blur
* noise
* weather simulation
* viewpoint variation
* object appearance variation

### Environment augmentation

* obstacle placement
* terrain distribution
* object position
* lighting
* weather
* camera pose

### Language augmentation

* paraphrasing
* synonyms
* spatial descriptions
* object attributes
* relational descriptions

Example:

```text
"red container"

"large red container"

"container beside the stairs"

"red box near the wall"
```

---

# 15. Training Objective

The initial objective is action regression/classification.

For waypoint prediction:

```text
L_waypoint =
    λx L_x
  + λy L_y
  + λyaw L_yaw
```

For action type:

```text
L_action = CrossEntropy(action_prediction, action_target)
```

Total objective:

```text
L_total =
    λ1 L_action
  + λ2 L_waypoint
```

Future versions can incorporate:

* trajectory loss
* collision penalties
* temporal consistency
* contrastive grounding loss
* preference optimization
* reinforcement learning

---

# 16. Navigation Execution

The VLA produces a waypoint.

```text
VLA
 │
 ▼
[x, y, yaw]
 │
 ▼
ROS 2
 │
 ▼
Nav2 NavigateToPose
 │
 ▼
Global Planner
 │
 ▼
Local Controller
 │
 ▼
cmd_vel
 │
 ▼
Robot
```

Nav2 remains responsible for local trajectory generation and collision avoidance.

---

# 17. Closed-Loop Execution

The system operates continuously rather than predicting only once.

```text
           ┌──────────────────────┐
           │                      │
           ▼                      │
       Observation               │
           │                      │
           ▼                      │
          VLA                     │
           │                      │
           ▼                      │
        Action                    │
           │                      │
           ▼                      │
          Nav2                    │
           │                      │
           ▼                      │
         Robot                    │
           │                      │
           └──────────────────────┘
```

At every decision step:

```text
Observe → Predict → Act → Observe
```

This enables recovery from changing environments.

---

# 18. Recovery and Replanning

If the robot encounters an unexpected obstacle:

```text
VLA Action
    │
    ▼
Robot moves
    │
    ▼
Obstacle detected
    │
    ▼
Navigation failure
    │
    ▼
New observation
    │
    ▼
VLA re-evaluation
    │
    ▼
New waypoint
```

Potential recovery actions include:

```text
REPLAN
STOP
GO_AROUND
RECOVER
```

This provides a foundation for closed-loop embodied intelligence.

---

# 19. ROS 2 Architecture

Proposed ROS 2 node graph:

```text
                  /camera/image_raw
                         │
                         ▼
                ┌─────────────────┐
                │ Vision Encoder  │
                └────────┬────────┘
                         │
                         ▼
                  /vision/features
                         │
                         │
/instruction ────────────┤
                         │
/robot_state ────────────┤
                         │
/semantic_map ───────────┤
                         ▼
                ┌─────────────────┐
                │    VLA Node     │
                └────────┬────────┘
                         │
                         ▼
                  /vla/action
                         │
                         ▼
                ┌─────────────────┐
                │ Action Adapter  │
                └────────┬────────┘
                         │
                         ▼
                    /goal_pose
                         │
                         ▼
                       Nav2
                         │
                         ▼
                     /cmd_vel
```

---

# 20. Suggested ROS 2 Packages

```text
ros2_ws/src/
│
├── vla_core/
│   ├── models/
│   ├── inference/
│   ├── training/
│   └── utils/
│
├── vla_ros/
│   ├── nodes/
│   ├── msg/
│   ├── srv/
│   └── action/
│
├── vla_navigation/
│   ├── waypoint_adapter/
│   ├── goal_manager/
│   └── recovery/
│
├── semantic_perception/
│   ├── segmentation/
│   ├── projection/
│   └── semantic_mapping/
│
├── dataset_tools/
│   ├── collector/
│   ├── converter/
│   ├── validator/
│   └── instruction_generator/
│
└── simulation/
    ├── worlds/
    ├── models/
    └── launch/
```

---

# 21. Simulation Environment

The initial development environment uses:

```text
Ubuntu 22.04
ROS 2 Humble
Gazebo Harmonic
NVIDIA GPU
CUDA
PyTorch
```

The simulated robot should contain:

```text
RGB Camera
RGB-D Camera
LiDAR
IMU
Wheel Odometry
```

The environment contains a mixture of:

```text
Objects:
    containers
    boxes
    vehicles
    trees
    signs

Terrain:
    road
    grass
    dirt
    mud
    gravel
    rubble
    puddle
    trench
    stairs
```

---

> **Implementation note:** the reported experiments run in **VLA-Lite**, a 2D semantic-terrain simulator
> (`vla/sim/world.py`). It reproduces the policy's inputs: a robot-centred RGB view, a noisy semantic grid map,
> robot state, instructions and expert demonstrations. It runs thousands of closed-loop episodes on a CPU.
> The Gazebo world in `ros2_ws/src/simulation/` is the next step.

---

# 22. Domain Randomization

To reduce the simulation-to-real gap:

```text
Lighting
    +
Textures
    +
Object positions
    +
Terrain
    +
Weather
    +
Camera noise
    +
Sensor noise
```

are randomized during data generation.

Example:

```text
Training:
    sunny + cloudy + low light

Testing:
    unseen lighting configuration
```

---

# 23. Evaluation

The project is evaluated at multiple levels.

## 23.1 Language Grounding

Does the model identify the correct object?

```text
Grounding Accuracy
=
Correctly grounded targets
/
Total instructions
```

---

## 23.2 Navigation Success Rate

```text
NSR =
Successful Episodes
/
Total Episodes
```

---

## 23.3 Collision Rate

```text
Collision Rate =
Episodes with Collision
/
Total Episodes
```

---

## 23.4 Waypoint Error

```text
E_position =
sqrt(
    (x_pred - x_gt)^2 +
    (y_pred - y_gt)^2
)
```

---

## 23.5 Goal Completion

A navigation episode is considered successful when:

```text
distance(robot, target) < threshold
```

and the correct semantic target has been reached.

---

## 23.6 Instruction Generalization

Evaluate on instructions that differ from training instructions.

Example:

### Training

```text
"Go to the container."
```

### Testing

```text
"Navigate toward the large red container beside the stairs."
```

---

# 24. Benchmark Design

The benchmark should contain several task categories.

### Task A — Object Navigation

```text
"Go to the red container."
```

### Task B — Attribute Grounding

```text
"Go to the blue box."
```

### Task C — Spatial Relations

```text
"Go to the container beside the stairs."
```

### Task D — Terrain Constraints

```text
"Reach the truck while avoiding mud."
```

### Task E — Multi-condition Instructions

```text
"Go to the red container near the stairs and avoid the puddle."
```

### Task F — Unseen Language

Test paraphrased instructions not present during training.

---

# 25. Baselines

The project compares the proposed approach against simpler navigation strategies.

## Baseline 1 — Classical Nav2

Known target coordinates are directly provided to Nav2.

```text
Goal Coordinates
      │
      ▼
     Nav2
```

---

## Baseline 2 — Vision + Planner

```text
RGB
 │
 ▼
Object Detection
 │
 ▼
Target Position
 │
 ▼
Nav2
```

---

## Baseline 3 — VLM + Navigation

```text
RGB + Language
      │
      ▼
     VLM
      │
      ▼
Target
      │
      ▼
    Nav2
```

---

## Proposed System

```text
RGB
+
Language
+
Robot State
+
Semantic Map
       │
       ▼
      VLA
       │
       ▼
    Action
       │
       ▼
     Nav2
```

The benchmark should quantify whether multimodal/action-conditioned learning improves instruction following and robustness.

---

# 26. Ablation Studies

To understand which components contribute to performance:

### Ablation A

Remove semantic map.

```text
RGB + Language
```

### Ablation B

Remove language.

```text
RGB + State
```

### Ablation C

Remove robot state.

```text
RGB + Language
```

### Ablation D

Remove LoRA fine-tuning.

```text
Frozen pretrained model
```

### Ablation E

Compare waypoint prediction against direct velocity prediction.

This helps establish whether the semantic representation and action abstraction provide measurable benefits.

---

# 27. Edge Deployment

The final deployment target is NVIDIA Jetson Orin.

The deployment architecture is:

```text
PyTorch
   │
   ▼
ONNX
   │
   ▼
TensorRT
   │
   ▼
Jetson Orin
```

The deployment benchmark should report:

```text
Model latency
Inference FPS
GPU memory
CPU utilization
End-to-end latency
Power consumption
```

The most important metric is **end-to-end action latency**:

```text
Camera Frame
     │
     ▼
Perception
     │
     ▼
VLA inference
     │
     ▼
Action generation
     │
     ▼
ROS2
     │
     ▼
Navigation command
```

---

# 28. Real Robot Deployment

After simulation validation, the system can be deployed on an autonomous ground robot.

Target configuration:

```text
Robot
 │
 ├── RGB/RGB-D Camera
 ├── LiDAR
 ├── IMU
 └── Wheel Odometry
       │
       ▼
   ROS 2 Humble
       │
       ├── Perception
       ├── Semantic Mapping
       ├── VLA
       └── Nav2
       │
       ▼
    Robot Base
```

The first real-world experiment should use a controlled indoor environment.

Example:

```text
Instruction:
"Go to the red box."

Robot:
    Observe
      ↓
    Ground target
      ↓
    Predict waypoint
      ↓
    Navigate
      ↓
    Reach target
```

---

# 29. Safety Architecture

The VLA should not directly control motors.

Instead:

```text
VLA
 │
 ▼
High-Level Action
 │
 ▼
Safety / Validation Layer
 │
 ▼
Nav2
 │
 ▼
Controller
 │
 ▼
Robot
```

The safety layer can reject:

* invalid coordinates
* unreachable targets
* dangerous actions
* commands outside workspace
* actions violating obstacle constraints

This preserves the reliability of conventional robotic control while allowing foundation models to provide high-level reasoning.

---

# 30. Failure Analysis

Every unsuccessful episode should be categorized.

Potential failure modes:

```text
1. Incorrect object grounding
2. Incorrect language interpretation
3. Incorrect waypoint
4. Semantic segmentation error
5. Localization error
6. Planning failure
7. Dynamic obstacle
8. VLA hallucination
9. Sensor failure
10. Simulation-to-real gap
```

Example failure log:

```text
Episode: 00421

Instruction:
"Go to the red container near the stairs."

Failure:
Wrong container selected.

Root cause:
Two visually similar containers.

Action:
Increase relational grounding supervision.
```

This is important for turning a demonstration project into a research-quality system.

---

# 31. Repository Structure

Actual layout of this repository:

```text
ROS2-VLA-Navigation/
├── README.md, LICENSE, requirements.txt, environment.yml
├── docker/                    Dockerfile (ROS 2 Humble + Nav2 + ros_gz), docker-compose.yml
├── configs/                   training.yaml, model.yaml, inference.yaml, navigation.yaml, classes.yaml
├── vla/
│   ├── sim/                   world.py (VLA-Lite simulator), planner.py (A* Nav2 stand-in),
│   │                          language.py (instructions + held-out splits), expert.py (demonstrations)
│   ├── models/                vision_encoder.py (ego CNN, BEV warp, map, state), language_encoder.py,
│   │                          backbone.py, action_head.py, lora.py, vla_policy.py
│   ├── training/              train.py, dataset.py, losses.py, metrics.py
│   └── inference/             inference.py (CLI), policy.py (runtime agent), safety.py (validation layer)
├── ros2_ws/src/
│   ├── robot_interfaces/      msg/VlaAction.msg, msg/SemanticGrid.msg
│   ├── vla_ros/               vla_node (policy node), launch/vla.launch.py
│   ├── vla_navigation/        action_adapter (safety + NavigateToPose), nav2 params, launch
│   ├── semantic_perception/   YOLO11-Seg mapping node, camera-to-grid projection
│   └── simulation/            worlds/vla_terrain.sdf, gazebo/robot launch files
├── dataset_tools/             collect.py, validate.py, convert.py, generate_instructions.py
├── evaluation/                closed_loop.py, baselines.py, benchmark.py, evaluate_navigation.py,
│                              evaluate_grounding.py, evaluate_latency.py
├── deployment/                export_onnx.py, build_engine.sh, jetson/
├── experiments/               scripts/ (run_all_training.sh, plot_episodes.py), logs/, results/
├── checkpoints/               trained models used in §39 (best.pt + train_log.json per run)
├── docs/                      architecture.md, dataset.md, training.md, deployment.md
├── tests/                     test_core.py
└── assets/                    demo_episode.png, inference_example.png
```

The `dataset/` folder is not shipped; regenerate it with `python dataset_tools/collect.py` (deterministic seeds).

---

# 32. Installation

## Requirements

Benchmark, training and evaluation (CPU is enough; a GPU speeds up training):

```text
Python 3.10+
PyTorch 2.x
OpenCV, NumPy, PyYAML, Matplotlib, ONNX, ONNX Runtime
```

Full robotics stack:

```text
Ubuntu 22.04
ROS 2 Humble + Nav2
Gazebo Harmonic (ros_gz)
NVIDIA GPU + CUDA 12.x (optional)
```

Clone repository:

```bash
git clone https://github.com/<YOUR_USERNAME>/ROS2-VLA-Navigation.git

cd ROS2-VLA-Navigation
```

Create environment:

```bash
python3 -m venv .venv

source .venv/bin/activate
```

Install Python dependencies:

```bash
pip install -r requirements.txt
python -m pytest -q tests        # 9 unit tests: simulator, planner, safety layer, model, LoRA, projection
```

Build ROS 2 workspace:

```bash
cd ros2_ws

source /opt/ros/humble/setup.bash

colcon build --symlink-install

source install/setup.bash

export PYTHONPATH=$PYTHONPATH:$(pwd)/..   # nodes import the vla core library
```

---

# 33. Running Simulation

**VLA-Lite (2D benchmark, no ROS needed):** see §35–38. All reported results use it.

**Gazebo + ROS 2** (packages and launch files are included but have not been run yet):

Launch Gazebo:

```bash
ros2 launch simulation gazebo.launch.py
```

Launch robot (topic bridge; spawn your robot model alongside):

```bash
ros2 launch simulation robot.launch.py
```

Launch Nav2:

```bash
ros2 launch vla_navigation navigation.launch.py
```

Launch perception (YOLO11-Seg + depth projection → `/semantic_map`):

```bash
ros2 launch semantic_perception perception.launch.py
```

Launch VLA (policy node + safety/action adapter → Nav2 `NavigateToPose`):

```bash
ros2 launch vla_ros vla.launch.py checkpoint:=checkpoints/full/best.pt
```

---

# 34. Example Command

Send a language instruction:

```bash
ros2 topic pub --once \
    /instruction \
    std_msgs/msg/String \
    "{data: 'Go to the red container near the stairs.'}"
```

The expected pipeline is:

```text
/instruction ─► vla_node ─► /vla/action (robot_interfaces/VlaAction)
                                │
                                ▼
                 action_adapter: SafetyValidator ─► Nav2 NavigateToPose
                                │                      │
                                ▼                      ▼
                     /vla/avoid_classes             /cmd_vel ─► Robot
```

---

# 35. Training

Generate and validate the dataset:

```bash
python dataset_tools/collect.py --out dataset --train-scenes 20000     # ~2.5 min on 2 cores
python dataset_tools/validate.py --dataset dataset
python dataset_tools/generate_instructions.py --per-task 3             # inspect language splits
```

Convert to the per-episode folder layout (§13) and back:

```bash
python dataset_tools/convert.py --input dataset/train.npz --output dataset_episodes --to-episodes 100
python dataset_tools/convert.py --input dataset_episodes --output dataset/custom.npz --to-npz
```

Start training:

```bash
python vla/training/train.py --config configs/training.yaml --name full
python vla/training/train.py --config configs/training.yaml --name rgb_lang_state --no-map   # ablation
bash experiments/scripts/run_all_training.sh        # every model in §39 (~1.5 h on 2 CPU cores)
```

Configuration used for the reported results (`configs/training.yaml`):

```yaml
model:
  backbone: vla_lite_transformer   # from scratch (no pretrained VLM reachable)
  d: 64
  layers: 3
  heads: 4
  ffn: 128

lora:
  r: 8
  alpha: 16

training:
  seed: 42
  batch_size: 64
  learning_rate: 1.0e-3            # one-cycle, AdamW, weight decay 0.01
  epochs: 8
  map_noise_aug: 0.03              # resample semantic-map label noise per batch

action:
  type: waypoint
  dimensions: 3
```

LoRA adaptation from an existing checkpoint:

```bash
python vla/training/train.py --name adapt_lora --init checkpoints/source_pretrain/best.pt --adapt lora --epochs 3
```

---

# 36. Inference

Run standalone inference:

```bash
python vla/inference/inference.py \
    --checkpoint checkpoints/full/best.pt \
    --task E_multi --seed 1 \
    --save-image assets/inference_example.png
```

Actual output:

```text
Instruction:
Navigate to the green truck next to the stairs while avoiding the puddle.

Predicted action:
GO_TO

Waypoint:
x = 1.18
y = 1.52
yaw = -2.67

Avoid classes:
['puddle']

Confidence:
1.00

[ground truth target: green truck at x=1.25, y=1.50]
```

Pass `--instruction "..."` to use your own instruction in the simulated scene.

---

# 37. ROS 2 Inference

Run:

```bash
ros2 run vla_ros vla_node --ros-args -p checkpoint:=checkpoints/full/best.pt
```

Inspect output:

```bash
ros2 topic echo /vla/action
```

Message format (`robot_interfaces/msg/VlaAction`):

```text
action: GO_TO
x: 1.18
y: 1.52
yaw: -2.67
avoid_classes: [puddle]
confidence: 1.0
```

---

# 38. Evaluation

Run the full benchmark (baselines, ablations, generalization, adaptation, failure analysis → `experiments/results/`):

```bash
python evaluation/benchmark.py --episodes-per-task 50
```

Single agents:

```bash
python evaluation/evaluate_navigation.py --checkpoint checkpoints/full/best.pt --episodes-per-task 50
python evaluation/evaluate_navigation.py --baseline rule_parser --language unseen_vocab
```

Run grounding evaluation (open loop):

```bash
python evaluation/evaluate_grounding.py \
    --checkpoint checkpoints/full/best.pt --dataset dataset/test.npz
```

Run latency benchmark (PyTorch vs ONNX Runtime + end-to-end):

```bash
python evaluation/evaluate_latency.py
```

---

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

![Success by task](experiments/results/success_by_task.png)

**Key observations**

* Knowing the goal is not enough: the oracle-goal planner violates the language constraint in 74 % of
  D/E episodes, because "avoid the mud" never reaches it. The VLA's avoid-class output is injected into the costmap and
  gives **0 % violations**.
* Keyword detection without attributes or relations fails as soon as there are distractors (B: 42 %, C: 28 %).
* The full VLA is within the confidence interval of the hand-built pipeline on seen language (92.0 ± 3.1 vs 95.7 ± 2.3)
  while learning grounding, relations, constraints and STOP end-to-end from demonstrations.

![Demo episode](assets/demo_episode.png)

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

![Generalization](experiments/results/generalization.png)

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

---

# 41. Example End-to-End Scenario

### User instruction

```text
"Go to the red container near the stairs while avoiding the muddy area."
```

### Step 1 — Visual observation

```text
Camera
   │
   ▼
RGB Image
```

### Step 2 — Semantic perception

```text
YOLO11-Seg

container → red
stairs    → detected
mud       → detected
```

### Step 3 — Spatial grounding

```text
Container:
    x = 7.2
    y = 5.1

Stairs:
    x = 6.8
    y = 4.7

Mud:
    x = 5.2
    y = 3.9
```

### Step 4 — VLA reasoning

The policy selects a target and produces:

```text
GO_TO
target = [7.2, 5.1, 1.57]
```

### Step 5 — Navigation

```text
Waypoint
    ↓
Nav2
    ↓
Collision-aware trajectory
    ↓
Robot
```

### Step 6 — Re-observation

The robot observes the environment again.

```text
Observation
     ↓
VLA
     ↓
Continue / Replan / Stop
```

---

# 42. Research Questions

The project investigates several questions:

### Q1

Can a vision-language model reliably ground natural-language instructions in an unfamiliar robotic environment?

### Q2

Does adding semantic terrain information improve navigation performance?

### Q3

Can parameter-efficient fine-tuning adapt a pretrained multimodal model to robot navigation?

### Q4

How well does the learned policy generalize to unseen objects, environments, and language descriptions?

### Q5

What is the trade-off between model size and real-time inference latency?

### Q6

Can the model operate effectively when deployed on resource-constrained edge hardware?

---

### Findings so far (VLA-Lite, see §39)

* **Q1:** in distribution, yes. 95 % closed-loop grounding with distractors, spatial relations and STOP cases. Not yet on unseen nouns (37 % success).
* **Q2:** yes. +9.3 points success, 0.53 → 0.21 m waypoint error, with the biggest gains on spatial / multi-condition tasks.
* **Q3:** the mechanism works. LoRA with 11 % of parameters recovers 79 % vs 90 % (full fine-tune) on new terrain-constraint tasks. Not yet tested on a pretrained VLM.
* **Q4:** robust to unseen phrasing (−8 pts) and lighting (−4 pts), weak on unseen vocabulary.
* **Q5/Q6:** a 0.38 M-parameter policy runs at 2.2 ms (ONNX Runtime) on 2 CPU cores. Jetson is not measured yet.

---

# 43. Future Work

Planned extensions include:

* continuous action prediction
* direct velocity prediction
* temporal observation history
* video-language-action modeling
* 3D scene representations
* semantic memory
* long-horizon task planning
* dynamic obstacle reasoning
* reinforcement learning
* preference optimization
* real-world data collection
* multi-robot coordination
* manipulation + navigation
* mobile manipulation
* uncertainty-aware action selection

The long-term architecture is:

```text
                Language
                    │
                    ▼
              Foundation Model
                    │
          ┌─────────┴─────────┐
          ▼                   ▼
       Vision              Memory
          │                   │
          └─────────┬─────────┘
                    ▼
              World Model
                    │
                    ▼
                 VLA
                    │
                    ▼
                 Action
                    │
                    ▼
            Planner / Controller
                    │
                    ▼
                  Robot
                    │
                    └────────► Observation
```

---

# 44. Engineering Contributions

The project focuses on the complete embodied AI pipeline rather than only model training.

### Foundation Models

* Vision-language modeling
* multimodal fusion
* parameter-efficient fine-tuning
* action prediction

### Computer Vision

* semantic segmentation
* visual grounding
* object localization
* terrain understanding

### Robotics

* ROS 2
* Nav2
* semantic mapping
* localization
* navigation
* closed-loop execution

### Systems

* PyTorch
* ONNX
* TensorRT
* CUDA
* Jetson deployment

### Evaluation

* navigation success
* collision rate
* grounding accuracy
* waypoint error
* latency
* GPU memory
* ablation studies

---

# 45. Why This Architecture?

The project deliberately combines foundation models with classical robotics.

Foundation models are used for:

```text
Language Understanding
+
Visual Grounding
+
High-Level Decision Making
```

Classical robotics is used for:

```text
Localization
+
Motion Planning
+
Collision Avoidance
+
Low-Level Control
```

This produces a hybrid architecture:

```text
         FOUNDATION MODEL
               │
       High-level reasoning
               │
               ▼
        Action / Waypoint
               │
               ▼
       CLASSICAL ROBOTICS
               │
     Planning + Control
               │
               ▼
             Robot
```

This separation allows the project to investigate foundation-model capabilities without requiring the VLA to independently learn every aspect of robot control.

---

# 46. Project Status

| Component              | Status         |
| ---------------------- | -------------- |
| VLA-Lite 2D benchmark simulator | 🟢 Done (`vla/sim/`) |
| Dataset pipeline       | 🟢 Done (collect / validate / convert / instructions) |
| VLA model + action head | 🟢 Done (from-scratch backbone) |
| LoRA fine-tuning       | 🟢 Implemented + adaptation study |
| Closed-loop navigation | 🟢 Done in VLA-Lite |
| Benchmark, baselines, ablations | 🟢 Done in VLA-Lite (§39) |
| ONNX export            | 🟢 Done (parity 5.7e-6) |
| ROS 2 packages (nodes, msgs, launch) | 🟡 Written, not yet run on ROS 2 |
| Gazebo environment     | 🟡 Starter world + launch files, untested |
| Semantic perception    | 🟢 Available (author's YOLO11-Seg); ROS adapter + projection written |
| Pretrained VLM integration | 🔴 Planned (not reachable in the build environment) |
| Jetson deployment      | 🔴 Planned (`deployment/build_engine.sh` ready) |
| Real robot evaluation  | 🔴 Planned |

> **Note:** All numbers in §39–40 come from the VLA-Lite benchmark and CPU runs described there. No Gazebo, Jetson or
> real-robot numbers are claimed.

---

# 47. Reproducibility

All experiments record their configuration in each checkpoint (`config`, modality flags, vocabulary, LoRA settings,
validation metrics). Training logs: `experiments/logs/`, `checkpoints/*/train_log.json`.

Reported run:

```yaml
experiment:
  name: vla_lite_semantic_navigation_v2

environment:
  simulator: VLA-Lite 2D (vla/sim), map noise 0.03
  ros: not used for reported numbers
  gazebo: not used for reported numbers

model:
  backbone: vla_lite_transformer (d=64, 3 layers, 382,732 params)
  precision: fp32
  lora: r=8, alpha=16 (adaptation study only)

training:
  seed: 42
  epochs: 8
  batch_size: 64
  dataset: 20,000 scenes / 40,000 samples (collect.py seed 1,000,000)

evaluation:
  closed_loop_scene_seed: 7000000
  episodes: 300 (50 per task)

hardware:
  cpu: 2 vCPU x86-64 cloud VM
  gpu: none
  python: 3.13, torch: 2.x CPU, onnxruntime: 1.2x
```

---

# 48. Citation

If this project contributes to research or publication, citations for the underlying foundation models, datasets, ROS 2, Nav2, and perception models will be added here.

```bibtex
@software{ros2_vla_navigation,
  title  = {ROS2-VLA-Navigation},
  author = {Arashdeep Singh},
  year   = {2026},
  url    = {https://github.com/<YOUR_USERNAME>/ROS2-VLA-Navigation}
}
```

---

# 49. Acknowledgements

This project builds upon the open-source robotics and machine-learning ecosystem, including:

* ROS 2
* Nav2
* Gazebo
* PyTorch
* Hugging Face
* NVIDIA CUDA
* NVIDIA TensorRT
* YOLO
* Open-source vision-language models

---

# 50. Roadmap

```text
Phase 1
│
├── ROS2 + Gazebo environment
├── Robot simulation
└── Navigation baseline
        │
        ▼
Phase 2
│
├── Semantic perception
├── Semantic mapping
└── Object grounding
        │
        ▼
Phase 3
│
├── Pretrained VLM
├── Multimodal input
└── Language grounding
        │
        ▼
Phase 4
│
├── Action head
├── Demonstration dataset
└── LoRA fine-tuning
        │
        ▼
Phase 5
│
├── VLA navigation
├── Closed-loop execution
└── Recovery
        │
        ▼
Phase 6
│
├── Benchmark
├── Ablation studies
└── Generalization experiments
        │
        ▼
Phase 7
│
├── ONNX
├── TensorRT
└── Jetson Orin
        │
        ▼
Phase 8
│
├── Real robot
├── Real-world evaluation
└── Research report
```

---

# 51. Final Goal

The final system aims to demonstrate the following capability:

```text
USER

"Go to the red container near the stairs,
but avoid the muddy area."

              │
              ▼

       VISION + LANGUAGE

              │
              ▼

       SEMANTIC WORLD MODEL

              │
              ▼

             VLA

              │
              ▼

       HIGH-LEVEL ACTION

              │
              ▼

             ROS 2

              │
              ▼

             Nav2

              │
              ▼

            ROBOT

              │
              ▼

       NEW OBSERVATION

              │
              └──────────────► VLA
```

The objective is not simply to make a robot respond to language.

The objective is to build a reproducible **embodied AI pipeline in which a multimodal foundation model is connected to perception, semantic understanding, navigation, and real-world robotic action.**

---

## Author

**Arashdeep Singh**

Robotics & AI Engineer
ROS 2 • Computer Vision • Foundation Models • Autonomous Navigation • Edge AI

GitHub: `https://github.com/ArashdeepSinghMaan`

---

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
