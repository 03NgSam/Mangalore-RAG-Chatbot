import os
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone

# Load environment variables
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_HOST = os.getenv("PINECONE_HOST")

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(host=PINECONE_HOST)

# Load embedding model
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

def embed_text(text):
    return embed_model.encode(text).tolist()

# ---------------------------------------------
# UI STARTS HERE
# ---------------------------------------------
st.title("Mangalore Tourism RAG Chatbot 🌴✨")

query = st.text_input("Ask something about Mangalore tourism:")

if st.button("Search"):
    if query.strip():
        q_emb = embed_text(query)
        result = index.query(vector=q_emb, top_k=4, include_metadata=True)
        matches = getattr(result, "matches", [])

        st.subheader("Top Results")
        for m in matches:
            meta = m.metadata or {}
            st.write(f"**Score:** {m.score}")
            st.write(meta.get("text", ""))
            st.write("---")
    else:
        st.warning("Please enter a question.")

