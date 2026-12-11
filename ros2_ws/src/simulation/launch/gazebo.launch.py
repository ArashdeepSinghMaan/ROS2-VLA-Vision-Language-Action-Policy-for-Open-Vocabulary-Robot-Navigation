import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    world = os.path.join(get_package_share_directory("simulation"), "worlds", "vla_terrain.sdf")
    gz = get_package_share_directory("ros_gz_sim")
    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(gz, "launch", "gz_sim.launch.py")),
            launch_arguments={"gz_args": f"-r {world}"}.items()),
    ])
