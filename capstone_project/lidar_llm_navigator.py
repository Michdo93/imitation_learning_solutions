import os
import gdown
import numpy as np
from llama_cpp import Llama
from sklearn.metrics.pairwise import cosine_similarity
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import Twist
import time

MODEL_PATH = "/home/user/ros2_ws/src/agentic_navigation/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
GDRIVE_FILE_ID = "1Xze3_o_VnzHxh6_De1mFYZGxB-KfGuvb"

latest_perception_data = "No perception data received yet."

def ensure_model_downloaded():
    if not os.path.exists(MODEL_PATH):
        print("⬇️ Model not found. Downloading from Google Drive...")
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        url = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"
        gdown.download(url, MODEL_PATH, quiet=False)
        print("✅ Model downloaded.")

class PerceptionSubscriber(Node):
    def __init__(self):
        super().__init__('lidar_perception_subscriber')
        self.subscription = self.create_subscription(
            String,
            'lidar_perception_info',
            self.perception_callback,
            10
        )
        self.cmd_vel_pub = self.create_publisher(Twist, '/fastbot_1/cmd_vel', 10)

    def perception_callback(self, msg):
        global latest_perception_data
        latest_perception_data = msg.data

    def move_forward(self, duration=3.0, speed=0.2):
        twist = Twist()
        twist.linear.x = speed
        start_time = time.time()
        print("🚀 Moving forward...")
        while time.time() - start_time < duration:
            self.cmd_vel_pub.publish(twist)
            time.sleep(0.1)
        # Stop
        twist.linear.x = 0.0
        self.cmd_vel_pub.publish(twist)
        print("🛑 Stopped.")

def summarize_perception(raw_data):
    obstacles = []
    for line in raw_data.split('\n'):
        if "Obstacle detected at" in line:
            parts = line.split()
            try:
                distance = float(parts[3])
                angle = float(parts[7].replace("°", ""))
                side = parts[8].strip("()")
                obstacles.append({"distance": distance, "angle": angle, "side": side})
            except:
                continue

    nearby = [o for o in obstacles if o['distance'] < 1.0]
    left = [o for o in obstacles if o['side'] == 'left']
    right = [o for o in obstacles if o['side'] == 'right']
    center = [o for o in obstacles if -10 <= o['angle'] <= 10]

    summary = []
    if nearby:
        summary.append(f"There are {len(nearby)} obstacles very close (less than 1 meter).")
    if left:
        min_left = min(o['distance'] for o in left)
        summary.append(f"Closest obstacle on the left is around {min_left:.2f} meters away.")
    if right:
        min_right = min(o['distance'] for o in right)
        summary.append(f"Closest obstacle on the right is around {min_right:.2f} meters away.")
    if center:
        min_center = min(o['distance'] for o in center)
        summary.append(f"Closest obstacle in front (center) is around {min_center:.2f} meters away.")
    if not summary:
        summary.append("No obstacles detected.")

    summary.append("If there are no obstacles around (within 2 meters), the rover should move forward for 3 seconds.")
    summary.append("If there are any obstacles present, don't move.")

    return "\n".join(summary)

# ========== KNOWLEDGE BASE ==========
def build_lidar_info():
    summarized = summarize_perception(latest_perception_data)
    # rules = [
    #     "If there are no obstacles in front (within 2 meters), the rover should move forward for 3 seconds.",
    #     "If obstacles are too close, avoid moving forward."
    # ]
    return [f"Perception summary: {summarized}"] #+ rules

# ========== EMBEDDING + RETRIEVAL ==========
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

def retrieve_context(query, top_k=2):
    LIDAR_INFO = build_lidar_info()
    vocab_builder = VocabularyBuilder(LIDAR_INFO)
    doc_embeddings = [vocab_builder.embed(doc) for doc in LIDAR_INFO]

    query_vec = vocab_builder.embed(query)
    sims = [cosine_similarity([query_vec], [doc])[0][0] for doc in doc_embeddings]
    top_indices = np.argsort(sims)[::-1][:top_k]
    matched = [LIDAR_INFO[i] for i in top_indices]
    print("\n📚 Retrieved context:")
    for m in matched:
        print(f"• {m}")
    return "\n".join(matched)

# ========== PROMPT ==========
def create_prompt(context, question):
    return f"""You are a robot's Lidar perception assistant.
Based on the given perception data, answer the user's questions and determine what the robot should do:
- Mention the approximate distance, angle, and side (left/right/center) wherever possible.
- If there is no obstacles, advise the robot to move forward.
- Otherwise, suggest it stays still.
- Keep answers concise.

Perception Data:
{context}

Question:
{question}

Answer:"""

# ========== MAIN LOOP ==========
def main():
    ensure_model_downloaded()
    rclpy.init()
    perception_node = PerceptionSubscriber()
    llm = Llama(model_path=MODEL_PATH, n_ctx=3000)

    print("🧠 Lidar Action Agent is Live!")
    while rclpy.ok():
        try:
            rclpy.spin_once(perception_node, timeout_sec=0.1)
            question = input("\n🧑‍🚀 You: ")
            if not question.strip():
                continue

            context = retrieve_context(question)
            prompt = create_prompt(context, question)

            response = llm(prompt, max_tokens=200, stop=["\n"] * 2)
            answer = response["choices"][0]["text"].strip()
            print(f"\n🤖 Lidar Assistant: {answer}")

            # Basic command execution from LLM response
            if any(phrase in answer.lower() for phrase in ["no obstacle", "0 obstacle", "0 obstacles", "no obstacles"]):
                perception_node.move_forward()
            else:
                print("🛑 Not moving, obstacle present")

        except KeyboardInterrupt:
            print("\n👋 Shutting down.")
            break

    perception_node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
