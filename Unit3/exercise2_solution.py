import os
import gdown
import numpy as np
from llama_cpp import Llama
from sklearn.metrics.pairwise import cosine_similarity
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

MODEL_PATH = "/home/user/ros2_ws/src/agentic_perception/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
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
        super().__init__('exercise2_imu_odom_perception_subscriber')
        self.subscription = self.create_subscription(
            String,
            'imu_odom_perception_info',
            self.perception_callback,
            10
        )

    def perception_callback(self, msg):
        global latest_perception_data
        latest_perception_data = msg.data

def summarize_perception(raw_data):
    lines = raw_data.split('\n')
    summary = []

    for line in lines:
        if 'Position' in line:
            summary.append(line)
        elif 'Orientation' in line:
            summary.append(line)
        elif 'Linear Acceleration' in line:
            summary.append(line)
        elif 'Linear Velocity' in line:
            summary.append(line)
        elif 'Angular Velocity' in line:
            summary.append(line)

    if not summary:
        return "No significant IMU-Odom data available."

    return "\n".join(summary)

# ========== KNOWLEDGE BASE ==========

def build_imu_odom_info():
    summarized = summarize_perception(latest_perception_data)
    lines = summarized.split('\n')
    return [f"Perception info: {line}" for line in lines if line.strip()]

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

# ========== RETRIEVAL ==========

def retrieve_context(query, top_k=3):
    IMU_ODOM_INFO = build_imu_odom_info()
    vocab_builder = VocabularyBuilder(IMU_ODOM_INFO)
    doc_embeddings = [vocab_builder.embed(doc) for doc in IMU_ODOM_INFO]

    query_vec = vocab_builder.embed(query)
    sims = [cosine_similarity([query_vec], [doc])[0][0] for doc in doc_embeddings]
    top_indices = np.argsort(sims)[::-1][:top_k]
    matched = [IMU_ODOM_INFO[i] for i in top_indices]
    print("\n📚 Retrieved context:")
    for m in matched:
        print(f"• {m}")
    return "\n".join(matched)

# ========== PROMPT CREATION ==========

def create_prompt(context, question):
    return f"""You are a robot's IMU and Odometry perception assistant.
Based on the given perception data, answer the user's questions about motion, orientation, and position:
- Mention the approximate position (x, y, z), orientation (quaternion values), linear acceleration, and velocities wherever possible.
- If no relevant data is available, state that clearly.
- Keep answers short and precise.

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

    print("🧠 IMU-Odom Assistant is Live!")
    while rclpy.ok():
        try:
            rclpy.spin_once(perception_node, timeout_sec=0.1)

            if latest_perception_data == "No perception data received yet.":
                print("\n⏳ Waiting for perception data...")
                continue  # Wait until actual perception data arrives

            question = input("\n🧑‍🚀 You: ")
            if not question.strip():
                continue

            context = retrieve_context(question)
            prompt = create_prompt(context, question)

            output = llm(prompt, max_tokens=200, stop=["\n\n", "\nUser:", "\n🧑‍🚀"])
            answer = output['choices'][0]['text'].strip() if 'choices' in output else output['content'].strip()
            print(f"\n🤖 IMU-Odom Assistant: {answer}")

        except KeyboardInterrupt:
            print("\n👋 Shutting down.")
            break

    perception_node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()