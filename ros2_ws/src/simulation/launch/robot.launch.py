from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    # Bridge the topics the VLA stack consumes. Spawn your robot model (with RGB-D, LiDAR, IMU,
    # diff-drive) via ros_gz_sim `create` before/alongside this launch file.
    return LaunchDescription([
        Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen", arguments=[
            "/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image",
            "/camera/depth/image_raw@sensor_msgs/msg/Image[gz.msgs.Image",
            "/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
            "/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
            "/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
            "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
        ]),
    ])
