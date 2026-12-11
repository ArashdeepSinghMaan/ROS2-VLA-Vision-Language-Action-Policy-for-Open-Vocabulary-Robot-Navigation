from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(package="semantic_perception", executable="semantic_mapping", output="screen",
             parameters=[{"model": "yolo11n-seg.pt", "classes_yaml": "configs/classes.yaml"}]),
    ])
