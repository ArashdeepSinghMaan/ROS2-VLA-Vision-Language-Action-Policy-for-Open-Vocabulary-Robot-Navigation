# Deployment

```bash
python deployment/export_onnx.py --checkpoint checkpoints/full/best.pt   # merges LoRA, checks parity
python evaluation/evaluate_latency.py                                    # PyTorch vs ONNX Runtime, CPU
bash deployment/build_engine.sh                                          # on Jetson Orin (TensorRT)
```

ROS 2 bring-up (Humble):
```bash
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
export PYTHONPATH=$PYTHONPATH:$(pwd)/..        # vla core library
ros2 launch simulation gazebo.launch.py
ros2 launch simulation robot.launch.py
ros2 launch vla_navigation navigation.launch.py
ros2 launch semantic_perception perception.launch.py
ros2 launch vla_ros vla.launch.py checkpoint:=checkpoints/full/best.pt
ros2 topic pub --once /instruction std_msgs/msg/String "{data: 'Go to the red container near the stairs.'}"
```
The ROS 2 nodes, launch files and Gazebo world are written but have not been run (no ROS
installation in the environment that produced the results). The policy was trained on
VLA-Lite renders, so a real camera needs a real-image dataset or sim-to-real adaptation.
