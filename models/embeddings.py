# step3_create_embeddings.py

import os
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv
from tqdm import tqdm
import pickle


# Load environment variables
load_dotenv(dotenv_path="../.env")  

# Get API key
api_key = os.getenv("OPENAI_API_KEY")

# Initialize client
client = OpenAI(api_key=api_key)

# Load dataset
df = pd.read_csv(r"C:\Users\nikhi\OneDrive\Desktop\medical-chatbot\notebooks\medquad_preprocessed.csv")

# Prepare batching
texts = df["context"].tolist()
batch_size = 100  # adjust if needed
embeddings = []
batch_size = 100

print(f"⚡ Generating embeddings for {len(texts)} texts...")

for i in tqdm(range(0, len(texts), batch_size)):
    batch = texts[i:i+batch_size]
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=batch
    )
    batch_embeddings = [e.embedding for e in response.data]
    embeddings.extend(batch_embeddings)

# Save ONLY the embeddings
with open(r"C:\Users\nikhi\OneDrive\Desktop\medical-chatbot\data\medquad_embeddings.pkl", "wb") as f:
    pickle.dump(embeddings, f)

print("✅ Embeddings saved to data/medquad_embeddings.pkl")





