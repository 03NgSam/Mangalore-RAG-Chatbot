from pinecone import Pinecone
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("PINECONE_API_KEY")
host = os.getenv("PINECONE_HOST")

# Initialize pinecone
pc = Pinecone(api_key=api_key)

# Connect using HOST
index = pc.Index(host=host)

print("Connected successfully!")

import json

with open("MNG_TOURIST.json", "r", encoding="utf-8") as f:

    data = json.load(f)

print("Loaded", len(data), "entries")


from sentence_transformers import SentenceTransformer

# Load FREE embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

def embed_text(text):
    emb = model.encode(text)
    return emb.tolist()

vectors = []

for i, page in enumerate(data):
    text = page["content"]
    emb = embed_text(text)

    vectors.append((
        f"page_{i}",
        emb,
        {"text": text}
    ))

print("Prepared", len(vectors), "vectors")

index.upsert(vectors)
print("Inserted", len(vectors), "vectors into Pinecone!")

