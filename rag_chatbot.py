# rag_chatbot.py
import os
import json
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ---------------------------
# CONFIG / env
# ---------------------------
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_HOST    = os.getenv("PINECONE_HOST")   # host URL for your index
# If you used a different index name or namespace, set/adjust below:
PINECONE_INDEX_HOST = PINECONE_HOST

# Path to your uploaded JSON (using the path we discussed)
JSON_PATH = "/mnt/data/MNG_TOURIST.json"  # if you moved it to project folder, use "MNG_TOURIST.json"

# ---------------------------
# Connect to Pinecone
# ---------------------------
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(host=PINECONE_INDEX_HOST)

# ---------------------------
# Embedding model (free)
# ---------------------------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")  # outputs 384-d vectors

def embed_text(text):
    emb = embed_model.encode(text)
    return emb.tolist()

# ---------------------------
# Generation model (free HF)
# ---------------------------
GEN_MODEL_NAME = "google/flan-t5-small"  # small and fastish on CPU
tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL_NAME)
gen_model = AutoModelForSeq2SeqLM.from_pretrained(GEN_MODEL_NAME)

def generate_answer(prompt, max_length=256):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    out = gen_model.generate(**inputs, max_length=max_length, do_sample=False)
    answer = tokenizer.decode(out[0], skip_special_tokens=True)
    return answer

# ---------------------------
# Utility: build RAG prompt
# ---------------------------
def build_rag_prompt(query, contexts):
    """
    contexts: list of text strings (ordered by relevance)
    We'll prepend short instruction + contexts + query.
    """
    header = (
        "You are an assistant that answers questions about Mangaluru tourist information. "
        "Use the provided CONTEXTS to answer concisely and accurately. If the answer is not in the contexts, say you don't know and optionally provide general advice.\n\n"
    )
    ctx_text = ""
    for i, c in enumerate(contexts):
        ctx_text += f"[CONTEXT {i+1}]\n{c}\n\n"
    prompt = header + ctx_text + f"Question: {query}\nAnswer:"
    return prompt

# ---------------------------
# Search function (retrieve top-k contexts)
# ---------------------------
def retrieve_contexts(query, top_k=4):
    q_emb = embed_text(query)
    result = index.query(vector=q_emb, top_k=top_k, include_metadata=True)
    contexts = []
    # Defensive: some SDK versions return matches in result.matches or result["matches"]
    matches = getattr(result, "matches", None) or result.get("matches", [])
    for m in matches:
        # metadata may contain 'text' (we inserted page["content"] as metadata)
        text = None
        if hasattr(m, "metadata") and m.metadata:
            text = m.metadata.get("text") or m.metadata.get("content")
        elif isinstance(m, dict):
            text = (m.get("metadata") or {}).get("text")
        if text:
            # shorten context if too long
            contexts.append(text.strip())
    return contexts

# ---------------------------
# Optional: (Re)index the JSON file content to Pinecone
# If you've already inserted vectors, you can skip this block.
# ---------------------------
def reindex_json_to_pinecone(json_path, namespace=None, batch_size=32):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    vectors = []
    for i, page in enumerate(data):
        text = page.get("content", "")
        emb = embed_text(text)
        id_ = f"page_{i}"
        metadata = {"text": text, "page": page.get("page", None)}
        vectors.append((id_, emb, metadata))
        # batch upserts
        if len(vectors) >= batch_size:
            index.upsert(vectors, namespace=namespace)
            vectors = []
    if vectors:
        index.upsert(vectors, namespace=namespace)
    print("Reindexing complete.")

# ---------------------------
# Chat loop
# ---------------------------
def chat_loop():
    print("RAG Chatbot (type 'exit' or 'quit' to stop)\n")
    while True:
        query = input("You: ").strip()
        if not query:
            continue
        if query.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        contexts = retrieve_contexts(query, top_k=4)
        if not contexts:
            print("No relevant context found in vector DB.")
            continue

        prompt = build_rag_prompt(query, contexts)
        answer = generate_answer(prompt, max_length=256)
        print("\nAssistant:", answer)
        print("\n--- SOURCES ---")
        for i, c in enumerate(contexts):
            print(f"[{i+1}] {c[:300].replace('\\n',' ')}...")
        print("\n")

# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    # If you haven't inserted vectors or changed index, you may uncomment reindexing:
    # reindex_json_to_pinecone(JSON_PATH)

    print("Index ready. Starting chat.")
    chat_loop()
