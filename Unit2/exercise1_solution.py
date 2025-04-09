import os
import gdown
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from llama_cpp import Llama

# ========== MODEL SETUP ==========
MODEL_PATH = "/home/user/ros2_ws/src/ai_agents/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
GDRIVE_FILE_ID = "1Xze3_o_VnzHxh6_De1mFYZGxB-KfGuvb"

def ensure_model_downloaded():
    if not os.path.exists(MODEL_PATH):
        print("⬇️ Model not found. Downloading from Google Drive using gdown...")
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        url = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"
        gdown.download(url, MODEL_PATH, quiet=False)
        print("✅ Model downloaded successfully.")

# ========== KNOWLEDGE BASE ==========
DOCUMENTS = [
    "The odometry data gives the robot's current position and orientation.",
    "Laser scan detects obstacles using LIDAR sensors.",
    "The robot uses a differential drive to move forward and turn.",
    "If the laser scan detects a value below 1 meter, there is an obstacle nearby.",
    "The robot publishes sensor data using ROS2 topics like /odom and /scan."
]

# ========== TF-IDF SETUP ==========
vectorizer = TfidfVectorizer()
doc_vectors = vectorizer.fit_transform(DOCUMENTS)

def retrieve_context(query, top_k=2):
    query_vec = vectorizer.transform([query])
    sims = cosine_similarity(query_vec, doc_vectors).flatten()
    top_indices = sims.argsort()[::-1][:top_k]
    return "\n".join([DOCUMENTS[i] for i in top_indices])

# ========== PROMPT TEMPLATE ==========
def create_prompt(context, question):
    return f"""You are RoverBot, a helpful robotics assistant. Use the given context to answer the question.

Context:
{context}

User question:
{question}

Answer:"""

# ========== MAIN ==========
def main():
    ensure_model_downloaded()
    llm = Llama(model_path=MODEL_PATH, n_ctx=2048)

    print("🤖 RAG Agent ready! Ask something like 'how does the robot detect obstacles?'")
    while True:
        try:
            query = input("\n🧑‍🚀 You: ")
            if not query.strip():
                continue

            context = retrieve_context(query)
            prompt = create_prompt(context, query)

            response = llm(prompt, max_tokens=256, temperature=0.7)

            answer = response["choices"][0]["text"].strip()

            print(f"\n🤖 RoverBot (RAG): {answer}")

        except KeyboardInterrupt:
            print("\n👋 Exiting...")
            break

if __name__ == "__main__":
    main()