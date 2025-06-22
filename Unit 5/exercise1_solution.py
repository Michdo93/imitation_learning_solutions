import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose, PoseStamped
from nav_msgs.msg import Odometry
import math

class FormationController(Node):
    def __init__(self):
        super().__init__('exercise_1')

        # Parameters
        self.formation_type = 'triangle'  # 'line', 'triangle', or 'v'
        self.spacing = 1.0  # distance between robots

        self.leader_pose = None
        self.follower_ids = ['fastbot_2', 'fastbot_3']

        self.sub_leader = self.create_subscription(
            Odometry, '/fastbot_1/odom', self.leader_callback, 10)

        self.pub_goals = {
            rid: self.create_publisher(Pose, f'/{rid}/robot_action', 10)
            for rid in self.follower_ids
        }

        self.timer = self.create_timer(0.5, self.publish_formation)

    def leader_callback(self, msg):
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        self.leader_pose = (pos.x, pos.y, self.get_yaw(ori))

    def get_yaw(self, ori):
        # Convert quaternion to yaw
        x, y, z, w = ori.x, ori.y, ori.z, ori.w
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        return math.atan2(siny_cosp, cosy_cosp)

    def publish_formation(self):
        if self.leader_pose is None:
            return

        lx, ly, yaw = self.leader_pose
        spacing = self.spacing

        offsets = []
        if self.formation_type == 'line':
            offsets = [(spacing, 0), (2 * spacing, 0)]
        elif self.formation_type == 'triangle':
            offsets = [(spacing, spacing), (spacing, -spacing)]
        elif self.formation_type == 'v':
            angle = math.radians(45)
            offsets = [
                (spacing * math.cos(angle), spacing * math.sin(angle)),
                (spacing * math.cos(angle), -spacing * math.sin(angle))
            ]

        for rid, (dx, dy) in zip(self.follower_ids, offsets):
            gx = lx + dx * math.cos(yaw) - dy * math.sin(yaw)
            gy = ly + dx * math.sin(yaw) + dy * math.cos(yaw)

            pose = Pose()
            pose.position.x = gx
            pose.position.y = gy
            self.pub_goals[rid].publish(pose)

            self.get_logger().info(f"Published goal to {rid}: ({gx:.2f}, {gy:.2f})")

def main(args=None):
    rclpy.init(args=args)
    node = FormationController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()
