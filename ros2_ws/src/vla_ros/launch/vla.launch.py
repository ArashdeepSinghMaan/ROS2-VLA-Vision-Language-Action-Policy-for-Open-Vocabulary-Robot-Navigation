from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    ckpt = LaunchConfiguration("checkpoint")
    return LaunchDescription([
        DeclareLaunchArgument("checkpoint", default_value="checkpoints/full/best.pt"),
        DeclareLaunchArgument("decision_rate_hz", default_value="1.0"),
        Node(package="vla_ros", executable="vla_node", output="screen",
             parameters=[{"checkpoint": ckpt, "decision_rate_hz": LaunchConfiguration("decision_rate_hz")}]),
        Node(package="vla_navigation", executable="action_adapter", output="screen"),
    ])
