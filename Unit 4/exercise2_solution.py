import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist

from math import atan2, sqrt

# ========== KNOWLEDGE BASE ==========
DOCUMENTS = [
    "astronaut is located at coordinates (2.76, 2.67).",
    "dog is located at coordinates (5.94, 5.49)."
]

OBJECT_POSITIONS = {
    "astronaut": (2.76, 2.67),
    "dog": (5.94, 5.49),
}

# ========== EMBEDDING SETUP ==========
class VocabularyBuilder:
    def __init__(self, docs):
        self.vocab = self.build_vocab(docs)

    def build_vocab(self, docs):
        vocab_set = set()
        for doc in docs:
            tokens = doc.lower().split()
            vocab_set.update(tokens)
        return sorted(list(vocab_set))

    def embed(self, text):
        tokens = text.lower().split()
        vec = np.zeros(len(self.vocab))
        for token in tokens:
            if token in self.vocab:
                vec[self.vocab.index(token)] = 1
        norm = np.linalg.norm(vec)
        return vec / norm if norm != 0 else vec

vocab_builder = VocabularyBuilder(DOCUMENTS)
doc_embeddings = [vocab_builder.embed(doc) for doc in DOCUMENTS]

# ========== AGENT NODE ==========
class RoverNavigator(Node):
    def __init__(self):
        super().__init__('rover_navigator')
        self.publisher = self.create_publisher(Twist, '/cmd_vel', 10)
        self.vocab_builder = vocab_builder
        self.doc_embeddings = doc_embeddings
        self.goal_position = None

        self.goal_threshold = 0.3  # meters
        self.angular_threshold = 0.1  # radians

        # Simulated robot state (replace with odometry subscription in real robot)
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_yaw = 0.0

        self.timer = self.create_timer(0.1, self.timer_callback)
        self.get_logger().info("RoverNavigator node started. Waiting for commands...")

        self.odom_sub = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10)

    def retrieve_goal_from_command(self, command):
        query_vec = self.vocab_builder.embed(command)
        sims = [cosine_similarity([query_vec], [doc])[0][0] for doc in self.doc_embeddings]
        best_idx = np.argmax(sims)
        best_doc = DOCUMENTS[best_idx]
        print("\n📚 Retrieved context:")
        print(f"• {best_doc}")

        obj_name = best_doc.split()[0].lower()
        if obj_name in OBJECT_POSITIONS:
            return OBJECT_POSITIONS[obj_name]
        else:
            return None

    def odom_callback(self, msg):
        self.current_x = msg.pose.pose.position.x
        self.current_y = msg.pose.pose.position.y

        # Extract yaw from quaternion
        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        self.current_yaw = atan2(siny_cosp, cosy_cosp)

    def timer_callback(self):
        if self.goal_position is None:
            return

        goal_x, goal_y = self.goal_position
        current_x, current_y = self.current_x, self.current_y

        distance_to_goal = np.linalg.norm([goal_x - current_x, goal_y - current_y])

        if distance_to_goal <= self.goal_threshold:
            twist_msg = Twist()
            twist_msg.linear.x = 0.0
            twist_msg.angular.z = 0.0
            self.publisher.publish(twist_msg)
            self.get_logger().info(f'✅ Goal reached at ({current_x:.2f}, {current_y:.2f}) — stopping.')
            self.get_logger().info('Shutting down the node...')
            rclpy.shutdown()
            return

        direction_to_goal = np.arctan2(goal_y - current_y, goal_x - current_x)
        yaw_error = direction_to_goal - self.current_yaw
        yaw_error = np.arctan2(np.sin(yaw_error), np.cos(yaw_error))

        if abs(yaw_error) > self.angular_threshold:
            twist_msg = Twist()
            twist_msg.linear.x = 0.0
            twist_msg.angular.z = 0.5 * yaw_error
            self.publisher.publish(twist_msg)
            self.get_logger().info(f'🔄 Correcting yaw: {yaw_error:.2f}')
            return

        twist_msg = Twist()
        twist_msg.linear.x = 0.3
        twist_msg.angular.z = 0.1 * yaw_error
        self.publisher.publish(twist_msg)
        self.get_logger().info(f'🚗 Moving toward goal... Distance: {distance_to_goal:.2f}')

def main(args=None):
    rclpy.init(args=args)
    navigator = RoverNavigator()

    try:
        while rclpy.ok():
            # Wait until no active goal
            while navigator.goal_position is not None and rclpy.ok():
                rclpy.spin_once(navigator, timeout_sec=0.1)

            # Ask for a new command
            command = input("\n🧑 You: ").strip()
            if not command:
                continue

            goal = navigator.retrieve_goal_from_command(command)
            if goal:
                navigator.goal_position = goal
                navigator.get_logger().info(f"📍 New goal set: {goal}")
            else:
                print("🤖 Sorry, I couldn't understand the goal.")

    except KeyboardInterrupt:
        print("\n👋 Shutting down rover agent.")
    finally:
        navigator.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
