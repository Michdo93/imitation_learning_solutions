import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu

class SlippageAgent(Node):
    def __init__(self):
        super().__init__('exercise_2')

        self.odom_velocity = None
        self.imu_acceleration = None

        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.create_subscription(Imu, '/imu/out', self.imu_callback, 10)

        self.create_timer(1.0, self.wait_for_input)

    def odom_callback(self, msg):
        self.odom_velocity = msg.twist.twist.linear.x

    def imu_callback(self, msg):
        self.imu_acceleration = msg.linear_acceleration.x

    def analyze_motion(self):
        if self.odom_velocity is None or self.imu_acceleration is None:
            return "📡 Still waiting for odometry and IMU data."

        vel = abs(self.odom_velocity)
        acc = abs(self.imu_acceleration)

        # Rule-based logic
        if vel > 0.5 and acc < 0.1:
            return "⚠️ Hmm, the robot seems to be moving (according to odometry), but there's very little acceleration — this might be wheel slippage!"
        elif vel < 0.1 and acc > 0.5:
            return "🌀 Strange! Acceleration is high but odometry shows little movement. Maybe the wheels are stuck or slipping."
        else:
            return f"✅ All good. Velocity: {vel:.2f} m/s, Acceleration: {acc:.2f} m/s²."

    def wait_for_input(self):
        try:
            print("\n🧑‍🚀 You: ", end="")
            user_input = input().lower().strip()

            if any(word in user_input for word in ["slip", "wheel", "motion", "odom", "imu", "acceleration", "velocity"]):
                response = self.analyze_motion()
            else:
                response = "🤖 RoverBot: I’m a motion-monitoring agent! Ask me about wheel slippage, odometry, or IMU data."

            print(f"\n🤖 RoverBot: {response}")

        except KeyboardInterrupt:
            self.destroy_node()
            rclpy.shutdown()

def main(args=None):
    rclpy.init(args=args)
    node = SlippageAgent()
    rclpy.spin(node)

if __name__ == '__main__':
    main()
