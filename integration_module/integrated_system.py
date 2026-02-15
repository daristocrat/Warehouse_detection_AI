import os
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

# -------------------------
# Load environment
# -------------------------
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

client = Groq(api_key=api_key)

# -------------------------
# Load ML Model
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(project_root, "model.pth")

class_names = ["fragile", "hazardous", "heavy"]

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -------------------------
# Load RAG Components
# -------------------------
rag_path = os.path.join(project_root, "RAG_module")

index = faiss.read_index(os.path.join(rag_path, "knowledge_base.index"))
documents = np.load(os.path.join(rag_path, "documents.npy"), allow_pickle=True)

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# -------------------------
# Functions
# -------------------------

def classify_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        _, pred = torch.max(outputs, 1)

    return class_names[pred.item()]


def retrieve(query, top_k=3):
    query_embedding = embed_model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    distances, indices = index.search(query_embedding, top_k)

    retrieved_docs = [documents[i] for i in indices[0]]
    return retrieved_docs


def generate_llm_response(query, retrieved_docs):
    context = "\n\n".join(retrieved_docs)

    prompt = f"""
You are a warehouse robotics assistant.

Use ONLY the provided context to answer.

Context:
{context}

Question:
{query}
"""

    completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": "You are a warehouse robotics assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3,
        max_tokens=300
    )

    return completion.choices[0].message.content


# -------------------------
# Main Integration Flow
# -------------------------
if __name__ == "__main__":

    image_path = input("Enter image path: ")

    predicted_class = classify_image(image_path)

    print("\nPredicted Category:", predicted_class)

    # Auto-generate query
    query = f"How should {predicted_class} items be handled in warehouse?"

    print("\nGenerated Query:", query)

    retrieved = retrieve(query)

    answer = generate_llm_response(query, retrieved)

    print("\nFinal System Response:\n")
    print(answer)
