"""VLA policy node.

Subscribes : /camera/image_raw (sensor_msgs/Image), /instruction (std_msgs/String),
             /odom (nav_msgs/Odometry), /semantic_map (robot_interfaces/SemanticGrid)
Publishes  : /vla/action (robot_interfaces/VlaAction)

Runs the policy at `decision_rate_hz` once an instruction and all observations are
available (closed-loop Observe -> Predict -> Act). The VLA core library (repo-root `vla/`)
must be importable, e.g. `export PYTHONPATH=$PYTHONPATH:<repo root>`.

NOTE: written against ROS 2 Humble APIs but not executed in the environment used to
produce the reported benchmark results (no ROS installation was available there).
"""
import math

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from robot_interfaces.msg import SemanticGrid, VlaAction


def image_to_numpy(msg: Image) -> np.ndarray:
    arr = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
    arr = arr.reshape(msg.height, msg.width, 3)
    return arr[..., ::-1].copy() if msg.encoding.lower().startswith("bgr") else arr


def yaw_from_quat(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class VLANode(Node):
    def __init__(self):
        super().__init__("vla_node")
        self.declare_parameter("checkpoint", "checkpoints/full/best.pt")
        self.declare_parameter("decision_rate_hz", 1.0)
        self.declare_parameter("image_size", 96)
        from vla.inference.policy import VLAAgent
        from vla.training.train import load_policy
        model, tok, _ = load_policy(self.get_parameter("checkpoint").value)
        self.agent = VLAAgent(model, tok)
        self.size = int(self.get_parameter("image_size").value)
        self.img = self.sem = self.state = self.instruction = None
        self.origin = (0.0, 0.0)
        self.create_subscription(Image, "/camera/image_raw", self.on_image, 1)
        self.create_subscription(String, "/instruction", self.on_instruction, 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(SemanticGrid, "/semantic_map", self.on_map, 1)
        self.pub = self.create_publisher(VlaAction, "/vla/action", 10)
        self.create_timer(1.0 / self.get_parameter("decision_rate_hz").value, self.step)
        self.get_logger().info("VLA node ready")

    def on_image(self, m):
        self.img = cv2.resize(image_to_numpy(m), (self.size, self.size), interpolation=cv2.INTER_AREA)

    def on_instruction(self, m):
        self.instruction = m.data
        self.get_logger().info(f"instruction: {m.data!r}")

    def on_odom(self, m):
        p, t = m.pose.pose, m.twist.twist
        self.state = np.array([p.position.x - self.origin[0], p.position.y - self.origin[1],
                               yaw_from_quat(p.orientation), t.linear.x, t.angular.z], np.float32)

    def on_map(self, m):
        self.sem = np.array(m.data, np.uint8).reshape(m.height, m.width)
        self.origin = (m.origin.position.x, m.origin.position.y)

    def step(self):
        if any(v is None for v in (self.img, self.sem, self.state, self.instruction)):
            return
        a = self.agent.act({"image": self.img, "semmap": self.sem, "state": self.state,
                            "instruction": self.instruction})
        msg = VlaAction()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.action, msg.yaw, msg.confidence = a["action"], a["yaw"], a["confidence"]
        msg.x, msg.y = a["x"] + self.origin[0], a["y"] + self.origin[1]
        msg.avoid_classes, msg.instruction = a["avoid"], self.instruction
        self.pub.publish(msg)
        if a["action"] == "STOP":
            self.instruction = None  # task finished / not satisfiable: wait for a new one


def main():
    rclpy.init()
    node = VLANode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
