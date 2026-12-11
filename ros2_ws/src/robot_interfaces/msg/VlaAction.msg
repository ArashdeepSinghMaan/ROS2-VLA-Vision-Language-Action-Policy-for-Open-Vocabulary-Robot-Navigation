# High-level action produced by the VLA policy (README §7)
std_msgs/Header header
string action          # GO_TO | STOP | REPLAN | RECOVER
float32 x              # target position in the map frame [m]
float32 y
float32 yaw            # target heading [rad]
string[] avoid_classes # terrain classes the planner must treat as lethal
float32 confidence
string instruction
