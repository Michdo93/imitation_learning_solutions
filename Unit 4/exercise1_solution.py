import os
import re
import time
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from math import atan2, sqrt
import numpy as np

# =================== ROS2 Node to move rover ===================

class RoverNavigator(Node):
    def __init__(self):
        super().__init__('exercise_1')

        self.rover_x = 0.0
        self.rover_y = 0.0
        self.rover_yaw = 0.0  # current heading (radians)

        self.goal_x = None
        self.goal_y = None
        self.moving = False

        self.odom_sub = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10)

        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self.timer = self.create_timer(0.1, self.control_loop)

    def odom_callback(self, msg):
        self.rover_x = msg.pose.pose.position.x
        self.rover_y = msg.pose.pose.position.y

        # Extract yaw from quaternion
        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        self.rover_yaw = atan2(siny_cosp, cosy_cosp)

    def set_goal(self, x, y):
        self.goal_x = x
        self.goal_y = y
        self.moving = True
        self.get_logger().info(f"🚗 Moving to goal: ({x:.2f}, {y:.2f})")

    def control_loop(self):
        if not self.moving or self.goal_x is None or self.goal_y is None:
            # Publish zero velocity to be sure
            twist = Twist()
            self.cmd_vel_pub.publish(twist)
            return

        dx = self.goal_x - self.rover_x
        dy = self.goal_y - self.rover_y
        distance = sqrt(dx*dx + dy*dy)

        twist = Twist()

        if distance < 0.1:  # goal threshold
            twist.linear.x = 0.0
            twist.angular.z = 0.0
            self.cmd_vel_pub.publish(twist)
            self.get_logger().info(f"✅ Reached goal at ({self.goal_x:.2f}, {self.goal_y:.2f})")
            self.moving = False  # ✅ mark goal as reached
            return

        # Calculate direction and yaw error
        direction_to_goal = atan2(dy, dx)
        yaw_error = direction_to_goal - self.rover_yaw
        # Normalize yaw_error to [-pi, pi]
        yaw_error = atan2(np.sin(yaw_error), np.cos(yaw_error))

        angular_threshold = 0.1

        if abs(yaw_error) > angular_threshold:
            twist.linear.x = 0.0
            twist.angular.z = 0.5 * yaw_error
            self.get_logger().info(f"Yaw error: {yaw_error:.3f}, turning...")
        else:
            twist.linear.x = min(0.3, 0.3 * distance)
            twist.angular.z = 0.1 * yaw_error

        self.cmd_vel_pub.publish(twist)

# =================== Rule-Based Input Parsing ===================

def extract_coordinates(text):
    # Accept format: "go to x:<num> y:<num>"
    match = re.match(r"go to x:\s*(-?\d+\.?\d*)\s*y:\s*(-?\d+\.?\d*)", text.lower())
    if match:
        return float(match.group(1)), float(match.group(2))
    return None, None

# =================== Main with ROS2 ===================

def main():
    rclpy.init()
    rover_navigator = RoverNavigator()

    print("🤖 Rule-Based Goal Navigator is live.")
    print("Format: go to x:<number> y:<number>  (e.g., go to x:2.0 y:-3.5)")
    print("Type 'exit' to quit.\n")

    try:
        while rclpy.ok():
            user_input = input("🧑‍🚀 You: ").strip()
            if user_input.lower() in ['exit', 'quit']:
                print("👋 Bye!")
                break
            if not user_input:
                continue

            x, y = extract_coordinates(user_input)

            if x is not None and y is not None:
                print(f"🎯 Parsed goal coordinates: X = {x}, Y = {y}\n")
                rover_navigator.set_goal(x, y)
                while rover_navigator.moving and rclpy.ok():
                    rclpy.spin_once(rover_navigator, timeout_sec=0.1)
                    time.sleep(0.05)
            else:
                print("❌ Invalid format. Please use: go to x:<number> y:<number>\n")

            rclpy.spin_once(rover_navigator, timeout_sec=0.1)

    finally:
        rover_navigator.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
