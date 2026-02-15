import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

# Initialize Groq client
client = Groq(api_key=api_key)

# -----------------------------
# Load embedding model
# -----------------------------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# Load FAISS index and documents
# -----------------------------
base_dir = os.path.dirname(os.path.abspath(__file__))

index = faiss.read_index(os.path.join(base_dir, "knowledge_base.index"))

documents = np.load(
    os.path.join(base_dir, "documents.npy"), allow_pickle=True
)

file_names = np.load(
    os.path.join(base_dir, "file_names.npy"), allow_pickle=True
)

# -----------------------------
# Retrieval Function
# -----------------------------
def retrieve(query, top_k=3):
    query_embedding = embed_model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    distances, indices = index.search(query_embedding, top_k)

    retrieved_docs = []
    for i in indices[0]:
        retrieved_docs.append(documents[i])

    return retrieved_docs


# -----------------------------
# LLM Generation Function
# -----------------------------
def generate_llm_response(query, retrieved_docs):
    context = "\n\n".join(retrieved_docs)

    prompt = f"""
You are a warehouse robotics assistant.

Use ONLY the provided context to answer the question.
If the answer is not in the context, respond:
"Information not found in knowledge base."

Context:
{context}

Question:
{query}

Provide a clear, professional answer.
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


# -----------------------------
# Main Interactive Loop
# -----------------------------
if __name__ == "__main__":
    print("\nWarehouse RAG System (Groq Powered)")
    print("-------------------------------------")

    while True:
        query = input("\nEnter your query (or type 'exit'): ")

        if query.lower() == "exit":
            break

        retrieved = retrieve(query)

        answer = generate_llm_response(query, retrieved)

        print("\nLLM Generated Response:\n")
        print(answer)
