import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Get documents folder
base_dir = os.path.dirname(os.path.abspath(__file__))
docs_path = os.path.join(base_dir, "documents")

documents = []
file_names = []

# Read documents
for file in os.listdir(docs_path):
    if file.endswith(".txt"):
        with open(os.path.join(docs_path, file), "r", encoding="utf-8") as f:
            text = f.read()
            documents.append(text)
            file_names.append(file)

print(f"Loaded {len(documents)} documents.")

# Generate embeddings
embeddings = model.encode(documents)

# Convert to numpy
embeddings = np.array(embeddings).astype("float32")

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Save index and documents
faiss.write_index(index, os.path.join(base_dir, "knowledge_base.index"))
np.save(os.path.join(base_dir, "documents.npy"), np.array(documents))
np.save(os.path.join(base_dir, "file_names.npy"), np.array(file_names))

print("Knowledge base built successfully.")
