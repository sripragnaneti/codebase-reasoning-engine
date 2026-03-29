import json
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

# load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# initialize chroma client

client = chromadb.PersistentClient(path="./vector_db")
collection_name = "flasky_codebase"

# reset collection
try:
    client.delete_collection(collection_name)
except:
    pass

collection = client.create_collection(name=collection_name)

# load processed chunks
with open("processed_chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

documents = []
metadatas = []
ids = []

seen_ids = set()

for i, chunk in enumerate(chunks):
    chunk_id = chunk["id"]

    if chunk_id in seen_ids:
        chunk_id = f"{chunk_id}_{i}"

    seen_ids.add(chunk_id)

    documents.append(chunk["embedding_text"])
    metadatas.append({
        "file_path": chunk["file_path"],
        "symbol_name": chunk["symbol_name"],
        "type": chunk["type"]
    })
    ids.append(chunk_id)

# generate embeddings locally
embeddings = model.encode(documents).tolist()

collection.add(
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas,
    ids=ids
)

print("Vector store created successfully.")
print("Total vectors stored:", len(ids))