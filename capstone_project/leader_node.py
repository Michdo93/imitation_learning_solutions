import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose

class LeaderCommander(Node):
    def __init__(self):
        super().__init__('leader_commander')
        self.publisher = self.create_publisher(Pose, '/fastbot_1/robot_action', 10)
        self.get_logger().info("LeaderCommander started. Type 'x y' to send goals. Type 'exit' to quit.")
        self.timer = self.create_timer(0.1, self.prompt_loop)
        self.input_ready = False
        self.next_pose = None

    def prompt_loop(self):
        if not self.input_ready:
            self.input_ready = True
            self.get_user_input()

        if self.next_pose:
            self.publisher.publish(self.next_pose)
            self.get_logger().info(
                f"Sent leader to ({self.next_pose.position.x:.2f}, {self.next_pose.position.y:.2f})"
            )
            self.next_pose = None
            self.input_ready = False

    def get_user_input(self):
        try:
            line = input("Leader Goal > ").strip()
            if line.lower() == 'exit':
                print("Exiting.")
                rclpy.shutdown()
                return

            x_str, y_str = line.split()
            pose = Pose()
            pose.position.x = float(x_str)
            pose.position.y = float(y_str)
            self.next_pose = pose

        except ValueError:
            print("Invalid input. Enter as: x y")
        except KeyboardInterrupt:
            print("\nInterrupted. Exiting.")
            rclpy.shutdown()

def main(args=None):
    rclpy.init(args=args)
    node = LeaderCommander()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()