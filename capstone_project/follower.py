import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose, Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String
import math

class RobotExecutor(Node):
    def __init__(self, robot_id):
        super().__init__(f'{robot_id}_follower')
        self.robot_id = robot_id
        self.goal = None
        self.position = None
        self.yaw = None

        self.create_subscription(Pose, f'/{robot_id}/robot_action', self.goal_callback, 10)
        self.create_subscription(Odometry, f'/{robot_id}/odom', self.odom_callback, 10)
        self.cmd_pub = self.create_publisher(Twist, f'/{robot_id}/cmd_vel', 10)
        self.status_pub = self.create_publisher(String, f'/{robot_id}/task_done', 10)
        self.timer = self.create_timer(0.1, self.navigate)

    def goal_callback(self, msg):
        self.goal = (msg.position.x, msg.position.y)
        self.get_logger().info(f'{self.robot_id} received goal: {self.goal}')

    def odom_callback(self, msg):
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        self.position = (pos.x, pos.y)

        x = ori.x
        y = ori.y
        z = ori.z
        w = ori.w
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        self.yaw = math.atan2(siny_cosp, cosy_cosp)

    def navigate(self):
        if self.goal is None or self.position is None or self.yaw is None:
            return

        dx = self.goal[0] - self.position[0]
        dy = self.goal[1] - self.position[1]
        dist = math.hypot(dx, dy)
        goal_angle = math.atan2(dy, dx)
        angle_error = self.normalize_angle(goal_angle - self.yaw)

        cmd = Twist()

        if dist > 0.2:
            if abs(angle_error) > 0.2:
                cmd.angular.z = 1.0 * angle_error
                cmd.linear.x = 0.0
            else:
                cmd.angular.z = 0.5 * angle_error
                cmd.linear.x = min(0.5, dist)
        else:
            cmd.linear.x = 0.0
            cmd.angular.z = 0.0
            self.get_logger().info(f'{self.robot_id} reached goal {self.goal}')
            done_msg = String()
            done_msg.data = f'{self.robot_id}:done'
            self.status_pub.publish(done_msg)
            self.goal = None

        self.cmd_pub.publish(cmd)

    def normalize_angle(self, angle):
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle

class Follower(Node):
    def __init__(self, robot_id, offset):
        super().__init__(f'{robot_id}_follower')
        self.robot_id = robot_id
        self.offset = offset
        self.leader_pose = None

        self.cmd_pub = self.create_publisher(Pose, f'/{robot_id}/robot_action', 10)
        self.create_subscription(Odometry, '/fastbot_1/odom', self.leader_callback, 10)
        self.timer = self.create_timer(0.5, self.publish_follow_pose)

    def leader_callback(self, msg):
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        self.leader_pose = (pos.x, pos.y, ori.x, ori.y, ori.z, ori.w)

    def publish_follow_pose(self):
        if not self.leader_pose:
            return

        x, y, qx, qy, qz, qw = self.leader_pose

        siny_cosp = 2.0 * (qw * qz + qx * qy)
        cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        dx = self.offset[0] * math.cos(yaw) - self.offset[1] * math.sin(yaw)
        dy = self.offset[0] * math.sin(yaw) + self.offset[1] * math.cos(yaw)

        target_x = x + dx
        target_y = y + dy

        pose_msg = Pose()
        pose_msg.position.x = target_x
        pose_msg.position.y = target_y
        self.cmd_pub.publish(pose_msg)

        self.get_logger().info(f'{self.robot_id} following to ({target_x:.2f}, {target_y:.2f})')

def main(args=None):
    rclpy.init(args=args)

    # Robot executors
    robot_ids = ['fastbot_1', 'fastbot_2', 'fastbot_3']
    executors = [RobotExecutor(rid) for rid in robot_ids]

    # Followers for fastbot_2 and fastbot_3
    followers = [
        Follower('fastbot_2', (-1.0, 0.5)),
        Follower('fastbot_3', (-1.0, -0.5))
    ]

    try:
        while rclpy.ok():
            for node in executors + followers:
                rclpy.spin_once(node, timeout_sec=0.01)
    except KeyboardInterrupt:
        pass
    finally:
        for node in executors + followers:
            node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
