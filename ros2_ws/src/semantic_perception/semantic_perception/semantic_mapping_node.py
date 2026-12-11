"""Semantic mapping node: YOLO11-Seg masks + depth -> /semantic_map (SemanticGrid).

Wraps an existing YOLO11-Seg model (ultralytics) whose class names are mapped onto the
project class list in configs/classes.yaml. Camera pose comes from TF (map <- camera).

NOTE: integration skeleton for the author's existing perception stack; not executed in the
environment used for the reported benchmark results.
"""
import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

from robot_interfaces.msg import SemanticGrid

from .projection import project_labels_to_grid


def tf_to_matrix(t):
    q, p = t.transform.rotation, t.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [p.x, p.y, p.z]
    return T


class SemanticMapping(Node):
    def __init__(self):
        super().__init__("semantic_mapping")
        self.declare_parameter("model", "yolo11n-seg.pt")
        self.declare_parameter("classes_yaml", "configs/classes.yaml")
        self.declare_parameter("resolution", 0.25)
        self.declare_parameter("size", 32)
        from ultralytics import YOLO
        self.model = YOLO(self.get_parameter("model").value)
        cfg = yaml.safe_load(open(self.get_parameter("classes_yaml").value))
        self.classes = cfg["classes"]
        self.name_map = {k: self.classes.index(v) for k, v in cfg.get("yolo_to_project", {}).items()}
        self.res = self.get_parameter("resolution").value
        n = self.get_parameter("size").value
        self.shape = (n, n)
        self.votes, self.K, self.depth = None, None, None
        self.tf_buffer = Buffer()
        TransformListener(self.tf_buffer, self)
        self.create_subscription(CameraInfo, "/camera/camera_info", self.on_info, 1)
        self.create_subscription(Image, "/camera/depth/image_raw", self.on_depth, 1)
        self.create_subscription(Image, "/camera/image_raw", self.on_image, 1)
        self.pub = self.create_publisher(SemanticGrid, "/semantic_map", 1)

    def on_info(self, m):
        self.K = np.array(m.k).reshape(3, 3)

    def on_depth(self, m):
        self.depth = np.frombuffer(m.data, np.float32).reshape(m.height, m.width)

    def on_image(self, m):
        if self.K is None or self.depth is None:
            return
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        labels = np.full((m.height, m.width), -1, np.int64)
        r = self.model(img, verbose=False)[0]
        if r.masks is not None:
            for mask, cls in zip(r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
                name = r.names[cls]
                if name in self.name_map:
                    mk = mask.astype(bool)
                    if mk.shape != labels.shape:
                        import cv2
                        mk = cv2.resize(mask, (m.width, m.height)) > 0.5
                    labels[mk] = self.name_map[name]
        try:
            t = self.tf_buffer.lookup_transform("map", m.header.frame_id, rclpy.time.Time())
        except Exception:
            return
        self.votes, grid = project_labels_to_grid(labels, self.depth, self.K, tf_to_matrix(t), self.shape,
                                                  self.res, num_classes=len(self.classes), votes=self.votes)
        out = SemanticGrid()
        out.header.stamp, out.header.frame_id = m.header.stamp, "map"
        out.resolution, out.height, out.width = float(self.res), self.shape[0], self.shape[1]
        out.data = grid.flatten().tolist()
        self.pub.publish(out)


def main():
    rclpy.init()
    n = SemanticMapping()
    rclpy.spin(n)
    rclpy.shutdown()
