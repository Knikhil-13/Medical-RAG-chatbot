
import os
import pickle
import faiss
import numpy as np
import pandas as pd

# Paths
base_path = r"C:\Users\nikhi\OneDrive\Desktop\medical-chatbot\data"
os.makedirs(base_path, exist_ok=True)

embeddings_file = os.path.join(base_path, "medquad_embeddings.pkl")
faiss_index_file = os.path.join(base_path, "medquad_faiss.index")
metadata_file = os.path.join(base_path, "medquad_metadata.pkl")

# Load preprocessed dataset
df = pd.read_csv(r"C:\Users\nikhi\OneDrive\Desktop\medical-chatbot\notebooks\medquad_preprocessed.csv")

# Load embeddings (list of vectors)
with open(embeddings_file, "rb") as f:
    embeddings = pickle.load(f)

# Convert embeddings to numpy array
embeddings_np = np.array(embeddings, dtype="float32")

# Build FAISS index
dimension = embeddings_np.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings_np)

print(f"✅ FAISS index built with {index.ntotal} vectors")

# Save index + metadata (do NOT overwrite embeddings)
faiss.write_index(index, faiss_index_file)
df.to_pickle(metadata_file)

print(f"💾 Saved FAISS index to {faiss_index_file}")
print(f"💾 Saved metadata to {metadata_file}")


