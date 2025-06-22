import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Pose, PoseArray
from std_msgs.msg import String
import math

class CentralAllocator(Node):
    def __init__(self):
        super().__init__('exercise_2')
        self.robot_positions = {}         # actual current odom positions
        self.robot_predictions = {}       # predicted future positions
        self.current_tasks = {}           # robot_id -> current task
        self.task_assigned = []           # list of already assigned tasks
        self.robot_publishers = {}        # <- renamed to avoid conflict

        self.create_subscription(PoseArray, '/task_board', self.task_callback, 10)
        self.create_subscription(String, '/robot_status', self.status_callback, 10)

        for i in range(1, 4):
            robot_id = f'fastbot_{i}'
            self.create_subscription(Odometry, f'/{robot_id}/odom',
                                     lambda msg, r=robot_id: self.odom_callback(msg, r), 10)
            self.robot_publishers[robot_id] = self.create_publisher(Pose, f'/{robot_id}/robot_action', 10)

    def odom_callback(self, msg, robot_id):
        pos = msg.pose.pose.position
        self.robot_positions[robot_id] = (pos.x, pos.y)

        if robot_id not in self.current_tasks:
            self.robot_predictions[robot_id] = (pos.x, pos.y)

    def status_callback(self, msg: String):
        if ":done" in msg.data:
            robot_id = msg.data.split(":")[0]
            self.get_logger().info(f'{robot_id} finished task.')
            if robot_id in self.current_tasks:
                del self.current_tasks[robot_id]
                self.robot_predictions[robot_id] = self.robot_positions[robot_id]

    def task_callback(self, msg: PoseArray):
        if len(self.robot_positions) < 3:
            self.get_logger().info("Waiting for all robot positions...")
            return

        available_tasks = [t for t in msg.poses if t not in self.task_assigned]

        for robot_id in self.robot_positions:
            if robot_id in self.current_tasks:
                continue

            if available_tasks:
                predicted_pos = self.robot_predictions[robot_id]
                closest_task = min(available_tasks, key=lambda t: self.compute_cost(predicted_pos, t))

                self.assign_task(robot_id, closest_task)
                self.current_tasks[robot_id] = closest_task
                self.robot_predictions[robot_id] = (
                    closest_task.position.x,
                    closest_task.position.y
                )
                self.task_assigned.append(closest_task)
                available_tasks.remove(closest_task)

    def compute_cost(self, robot_pos, task_pose):
        rx, ry = robot_pos
        tx, ty = task_pose.position.x, task_pose.position.y
        return math.sqrt((rx - tx)**2 + (ry - ty)**2)

    def assign_task(self, robot_id, task_pose):
        self.robot_publishers[robot_id].publish(task_pose)
        self.get_logger().info(
            f'[ALLOCATOR] Assigned task ({task_pose.position.x:.2f}, {task_pose.position.y:.2f}) '
            f'to {robot_id} based on predicted position {self.robot_predictions[robot_id]}'
        )

def main(args=None):
    rclpy.init(args=args)
    node = CentralAllocator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
