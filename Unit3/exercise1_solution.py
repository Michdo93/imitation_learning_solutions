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

# ========== MODEL DOWNLOAD ==========
def ensure_model_downloaded():
    if not os.path.exists(MODEL_PATH):
        print("⬇️ Model not found. Downloading...")
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        url = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"
        gdown.download(url, MODEL_PATH, quiet=False)
        print("✅ Model downloaded.")

# ========== PERCEPTION SUBSCRIBER ==========
class PerceptionSubscriber(Node):
    def __init__(self):
        super().__init__('exercise1_safe_way_rag')
        self.subscription = self.create_subscription(
            String,
            'lidar_perception_info',
            self.perception_callback,
            10
        )

    def perception_callback(self, msg):
        global latest_perception_data
        latest_perception_data = msg.data

# ========== SUMMARIZATION ==========
def summarize_perception(raw_data):
    obstacles = []
    lines = raw_data.strip().split('\n')
    for line in lines:
        if "Obstacle detected at" in line:
            parts = line.split()
            try:
                distance = float(parts[3])
                angle = float(parts[7].replace("°", ""))
                side = parts[8].strip("()")
                obstacles.append({"distance": distance, "angle": angle, "side": side})
            except Exception:
                continue

    summary = []
    if obstacles:
        nearby = [o for o in obstacles if o['distance'] < 1.0]
        if nearby:
            summary.append(f"There are {len(nearby)} obstacles very close (less than 1 meter).")

        left = [o for o in obstacles if o['side'] == 'left']
        right = [o for o in obstacles if o['side'] == 'right']
        center = [o for o in obstacles if -10 <= o['angle'] <= 10]

        if left:
            summary.append(f"Closest left obstacle: {min(o['distance'] for o in left):.2f} m.")
        if right:
            summary.append(f"Closest right obstacle: {min(o['distance'] for o in right):.2f} m.")
        if center:
            summary.append(f"Closest center obstacle: {min(o['distance'] for o in center):.2f} m.")

        # Safe direction logic
        threshold = 1.0
        center_threshold = 1.2

        closest_left = min((o['distance'] for o in left), default=float('inf'))
        closest_right = min((o['distance'] for o in right), default=float('inf'))
        closest_center = min((o['distance'] for o in center), default=float('inf'))

        if closest_center > center_threshold:
            safe_direction = "go straight"
        elif closest_left > threshold and closest_right > threshold:
            safe_direction = "choose left or right"
        elif closest_left > closest_right:
            safe_direction = "go left"
        else:
            safe_direction = "go right"
    else:
        summary.append("No obstacles detected.")
        safe_direction = "go straight"

    summary.append(f"Safe direction to move: {safe_direction}.")
    return summary

# ========== KNOWLEDGE BASE ==========
def build_lidar_info():
    summarized = summarize_perception(latest_perception_data)
    return summarized  

# ========== EMBEDDING ==========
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
    LIDAR_INFO = build_lidar_info()  # This is now a list of elements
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

# ========== PROMPT CREATION ==========
def create_prompt(context, question):
    return f"""You are a robot's Lidar perception assistant.
- Keep answers short and clear.

Perception Data:
{context}

Question:
{question}

Answer:"""

# ========== MAIN ==========
def main():
    ensure_model_downloaded()

    rclpy.init()
    perception_node = PerceptionSubscriber()

    llm = Llama(model_path=MODEL_PATH, n_ctx=3000)

    print("🧠 Lidar Assistant is Live!")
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

        except KeyboardInterrupt:
            print("\n👋 Shutting down.")
            break

    perception_node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()