import os
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index(host=os.getenv("PINECONE_HOST"))

model = SentenceTransformer("all-MiniLM-L6-v2")

def embed(text):
    return model.encode(text).tolist()

query = "best beaches in Mangalore"

q_emb = embed(query)

result = index.query(
    vector=q_emb,
    top_k=3,
    include_metadata=True
)

for match in result.matches:
    print("\n--- Result ---")
    print(match.metadata["text"])
