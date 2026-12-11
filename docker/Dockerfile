FROM osrf/ros:humble-desktop
RUN apt-get update && apt-get install -y python3-pip ros-humble-navigation2 ros-humble-nav2-bringup \
    ros-humble-ros-gz && rm -rf /var/lib/apt/lists/*
WORKDIR /ws
COPY requirements.txt .
RUN pip3 install -r requirements.txt
COPY . .
RUN . /opt/ros/humble/setup.sh && cd ros2_ws && colcon build --symlink-install
ENV PYTHONPATH=/ws
CMD ["bash"]
