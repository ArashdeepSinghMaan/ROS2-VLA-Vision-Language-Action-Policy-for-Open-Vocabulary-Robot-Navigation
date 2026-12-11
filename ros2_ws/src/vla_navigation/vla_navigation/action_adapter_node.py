"""Action adapter: /vla/action -> safety validation -> Nav2 NavigateToPose.

* Validates each GO_TO with the shared SafetyValidator (workspace bounds, finite coords,
  goal-in-obstacle snapping) using a costmap derived from /semantic_map + avoid_classes.
* Publishes the language-derived avoid classes on /vla/avoid_classes so a semantic costmap
  layer can mark them lethal (layer plugin not included).
* Re-sends only when the goal moved more than `resend_threshold_m`, cancels on STOP, and
  reports REPLAN on Nav2 failure via /vla/status.

NOTE: written against ROS 2 Humble / Nav2 APIs; not executed in the environment used for
the reported benchmark results.
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import String

from robot_interfaces.msg import SemanticGrid, VlaAction


class ActionAdapter(Node):
    def __init__(self):
        super().__init__("vla_action_adapter")
        self.declare_parameter("resend_threshold_m", 0.5)
        from vla.inference.safety import SafetyValidator
        self.validator = SafetyValidator()
        self.client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.sem, self.res, self.origin = None, 0.25, (0.0, 0.0)
        self.current_goal, self.goal_handle = None, None
        self.create_subscription(SemanticGrid, "/semantic_map", self.on_map, 1)
        self.create_subscription(VlaAction, "/vla/action", self.on_action, 10)
        self.avoid_pub = self.create_publisher(String, "/vla/avoid_classes", 10)
        self.status_pub = self.create_publisher(String, "/vla/status", 10)

    def on_map(self, m):
        self.sem = np.array(m.data, np.uint8).reshape(m.height, m.width)
        self.res, self.origin = m.resolution, (m.origin.position.x, m.origin.position.y)
        h, w = self.sem.shape
        self.validator.ws = (0.0, 0.0, w * self.res, h * self.res)
        self.validator.res = self.res

    def status(self, s):
        self.status_pub.publish(String(data=s))

    def on_action(self, a: VlaAction):
        if a.action == "STOP":
            if self.goal_handle is not None:
                self.goal_handle.cancel_goal_async()
            self.current_goal = None
            self.status("STOPPED")
            return
        if a.action != "GO_TO" or self.sem is None:
            return
        from vla.sim.planner import build_costmap
        self.avoid_pub.publish(String(data=",".join(a.avoid_classes)))
        cost = build_costmap(self.sem, list(a.avoid_classes))
        local = {"action": "GO_TO", "x": a.x - self.origin[0], "y": a.y - self.origin[1],
                 "yaw": a.yaw, "confidence": a.confidence}
        v = self.validator.validate(local, cost)
        if not v.ok:
            self.status(f"REJECTED: {v.reason}")
            return
        r, c = v.goal_cell
        gx, gy = (c + 0.5) * self.res + self.origin[0], (r + 0.5) * self.res + self.origin[1]
        if self.current_goal and math.hypot(gx - self.current_goal[0], gy - self.current_goal[1]) < \
                self.get_parameter("resend_threshold_m").value:
            return
        self.send_goal(gx, gy, a.yaw)

    def send_goal(self, x, y, yaw):
        goal = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id = "map"
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = float(x), float(y)
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        goal.pose = ps
        if not self.client.wait_for_server(timeout_sec=2.0):
            self.status("REPLAN: navigate_to_pose server unavailable")
            return
        self.current_goal = (x, y)
        fut = self.client.send_goal_async(goal)
        fut.add_done_callback(self.on_goal_response)
        self.status(f"GO_TO {x:.2f} {y:.2f}")

    def on_goal_response(self, fut):
        self.goal_handle = fut.result()
        if not self.goal_handle.accepted:
            self.status("REPLAN: goal rejected by Nav2")
            self.current_goal = None
            return
        self.goal_handle.get_result_async().add_done_callback(self.on_result)

    def on_result(self, fut):
        code = fut.result().status
        self.status("SUCCEEDED" if code == 4 else f"REPLAN: nav2 status {code}")
        self.current_goal = None


def main():
    rclpy.init()
    n = ActionAdapter()
    try:
        rclpy.spin(n)
    finally:
        n.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
