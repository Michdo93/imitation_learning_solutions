import os
import re
import gdown
import numpy as np
from llama_cpp import Llama
from sklearn.metrics.pairwise import cosine_similarity
import time

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from math import atan2, sqrt

MODEL_PATH = "/home/user/ros2_ws/src/agentic_navigation/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
GDRIVE_FILE_ID = "1Xze3_o_VnzHxh6_De1mFYZGxB-KfGuvb"

def ensure_model_downloaded():
    if not os.path.exists(MODEL_PATH):
        print("⬇️ Model not found. Downloading from Google Drive...")
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        url = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"
        gdown.download(url, MODEL_PATH, quiet=False)
        print("✅ Model downloaded.")

# =================== ROS2 Node to move rover ===================

class RoverNavigator(Node):
    def __init__(self):
        super().__init__('goal_llm_navigator')

        self.rover_x = 0.0
        self.rover_y = 0.0
        self.rover_yaw = 0.0  # current heading (radians)

        self.goal_x = None
        self.goal_y = None
        self.moving = False

        self.odom_sub = self.create_subscription(
            Odometry,
            '/fastbot_1/odom',
            self.odom_callback,
            10)

        self.cmd_vel_pub = self.create_publisher(Twist, '/fastbot_1/cmd_vel', 10)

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

# ========== Knowledge Base of example commands with expected extraction ==========

EXAMPLES = [
    "go to 2, 0 → X: 2, Y: 0",
    "head to (3.1, -1.0) → X: 3.1, Y: -1.0",
    "navigate to x = -2.0 and y = 0.5 → X: -2.0, Y: 0.5",
    "move the robot to x: 1.5 y: 1.5 → X: 1.5, Y: 1.5",
    "reach coordinate 4.5 comma -3.2 → X: 4.5, Y: -3.2",
    "target is at 0,0 → X: 0, Y: 0",
    "drive to 5 -2 → X: 5, Y: -2",
    "I want you to go to 3.14 and -2.71 → X: 3.14, Y: -2.71"
]

# ========== Vocabulary and Embedding ==========

class VocabularyBuilder:
    def __init__(self, docs):
        self.vocab = self.build_vocab(docs)

    def build_vocab(self, docs):
        vocab_set = set()
        for doc in docs:
            tokens = doc.lower().replace(",", " ").replace("→", " ").split()
            vocab_set.update(tokens)
        return sorted(list(vocab_set))

    def embed(self, text):
        tokens = text.lower().replace(",", " ").replace("→", " ").split()
        vec = np.zeros(len(self.vocab))
        for token in tokens:
            if token in self.vocab:
                vec[self.vocab.index(token)] = 1
        norm = np.linalg.norm(vec)
        return vec / norm if norm != 0 else vec

# ========== Retrieval ==========

def retrieve_examples(user_input, top_k=3):
    vocab_builder = VocabularyBuilder(EXAMPLES)
    doc_embeddings = [vocab_builder.embed(doc) for doc in EXAMPLES]
    query_vec = vocab_builder.embed(user_input)
    sims = [cosine_similarity([query_vec], [doc])[0][0] for doc in doc_embeddings]
    top_indices = np.argsort(sims)[::-1][:top_k]
    matched = [EXAMPLES[i] for i in top_indices]
    print("\n📚 Retrieved examples:")
    for m in matched:
        print(f"• {m}")
    return matched

# ========== Prompt Creation ==========

def create_prompt(examples, user_input):
    prompt = "You are an assistant that extracts goal coordinates from user commands.\n"
    prompt += "Only output in this exact format: X: <number>, Y: <number>\n"
    prompt += "Examples:\n"
    for ex in examples:
        prompt += f"- {ex}\n"
    prompt += f"\nUser command:\n{user_input}\n"
    prompt += "Extracted coordinates:"
    return prompt

# ========== Regex Fallback ==========

def regex_extract(text):
    # Find first two floats or ints (allow negative and decimals)
    matches = re.findall(r'-?\d+(?:\.\d+)?', text)
    if len(matches) >= 2:
        return float(matches[0]), float(matches[1])
    return None, None

# =================== Main with ROS2 ===================

def main():
    ensure_model_downloaded()

    rclpy.init()

    # Initialize your LLM once here
    llm = Llama(model_path=MODEL_PATH, n_ctx=256, n_threads=2, use_mlock=False, n_batch=8)

    rover_navigator = RoverNavigator()

    print("🤖 Goal Parsing Assistant is live. Type your goal commands (e.g., 'go to 2,0').")
    print("Type 'exit' to quit.\n")

    try:
        while rclpy.ok():
            user_input = input("🧑‍🚀 You: ").strip()
            if user_input.lower() in ['exit', 'quit']:
                print("👋 Bye!")
                break
            if not user_input:
                continue

            # Your retrieval, prompt, and LLM code unchanged
            examples = retrieve_examples(user_input)
            prompt = create_prompt(examples, user_input)
            response = llm(prompt, max_tokens=20, stop=["\n"])
            llm_output = response["choices"][0]["text"].strip()
            print(f"🧠 LLM raw output: {llm_output}")

            match = re.search(r'X:\s*(-?\d+(?:\.\d+)?)[,\s]+Y:\s*(-?\d+(?:\.\d+)?)', llm_output)
            if match:
                x, y = float(match.group(1)), float(match.group(2))
            else:
                x, y = regex_extract(user_input)

            if x is not None and y is not None:
                print(f"🎯 Parsed goal coordinates: X = {x}, Y = {y}\n")
                rover_navigator.set_goal(x, y)
                while rover_navigator.moving and rclpy.ok():
                    rclpy.spin_once(rover_navigator, timeout_sec=0.1)
                    time.sleep(0.05)
            else:
                print("❌ Could not extract coordinates. Please try again with a clearer command.\n")

            rclpy.spin_once(rover_navigator, timeout_sec=0.1)

    finally:
        rover_navigator.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()

