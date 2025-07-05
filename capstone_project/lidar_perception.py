import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
import numpy as np

class LidarPerceptionServer(Node):
    def __init__(self):
        super().__init__('lidar_perception_server')
        self.scan_data = None

        self.subscription = self.create_subscription(
            LaserScan,
            '/fastbot_1/scan',
            self.scan_callback,
            10
        )

        self.publisher_ = self.create_publisher(String, 'lidar_perception_info', 10)

        self.timer = self.create_timer(1.0, self.publish_perception_info)  # Publish every 1 second

    def scan_callback(self, msg):
        self.scan_data = msg

    def publish_perception_info(self):
        if self.scan_data is None:
            return

        ranges = self.scan_data.ranges
        angle_min = self.scan_data.angle_min
        angle_increment = self.scan_data.angle_increment

        obstacles = []

        threshold = 2  # meters
        for idx, distance in enumerate(ranges):
            if distance < threshold:
                angle = angle_min + idx * angle_increment
                angle_deg = np.degrees(angle)
                side = "left" if angle_deg > 0 else "right" if angle_deg < 0 else "center"
                obstacles.append((distance, angle_deg, side))

        if not obstacles:
            description = "No obstacles detected within 2 meter range."
        else:
            description = "Obstacles detected:\n"
            for distance, angle_deg, side in obstacles:
                description += f"Obstacle detected at {distance:.2f} meters away at {angle_deg:.1f}° ({side})\n"

        msg = String()
        msg.data = description.strip()
        self.publisher_.publish(msg)

def main(args=None):
    print("Started publishing lidar perception information!")
    rclpy.init(args=args)
    node = LidarPerceptionServer()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()
