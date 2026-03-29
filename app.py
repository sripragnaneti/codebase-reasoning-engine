import os
import time
from flask import Flask, request, jsonify, send_file
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import chromadb
from chromadb.config import Settings
import indexer

app = Flask(__name__)

# ==========================================
# Initialize AI Models on Startup
# ==========================================
print("Loading Embedding Model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

print("Loading LLM Generative Model (SmolLM2)...")
generator = pipeline("text-generation", model="HuggingFaceTB/SmolLM2-360M-Instruct")

print("Connecting to ChromaDB...")
client = chromadb.PersistentClient(path="./vector_db")

# Default collection fallback
active_collection_name = "flasky_codebase"

def get_active_collection():
    try:
        return client.get_collection(name=active_collection_name)
    except Exception:
        return None

@app.route("/")
def index():
    # Serves the beautiful UI html file
    return send_file('index.html')

@app.route("/api/query", methods=["POST"])
def query_api():
    data = request.json
    user_query = data.get("query", "")
    
    if not user_query:
        return jsonify({"error": "Empty query"}), 400

    coll = get_active_collection()
    if not coll:
        return jsonify({"error": "No active repository indexed."}), 400

    global_start = time.time()

    # 1. Retrieve
    retrieval_start = time.time()
    query_embedding = embedding_model.encode([user_query]).tolist()
    results = coll.query(
        query_embeddings=query_embedding,
        n_results=5
    )
    retrieval_time = time.time() - retrieval_start
    total_repo_chunks = coll.count()

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    contexts = []
    seen_code = set()
    retrieved_chunks_info = []

    for i in range(len(documents)):
        metadata = metadatas[i]
        code_chunk = documents[i].strip()
        
        if code_chunk in seen_code:
            continue
        seen_code.add(code_chunk)

        if len(seen_code) > 3:
            break

        contexts.append(f"File: {metadata['file_path']} | Symbol: {metadata['symbol_name']}\n{code_chunk}")
        
        # Package for frontend visuals
        code_lines = code_chunk.split('\n')
        preview_code = '\n'.join(code_lines[:12]) + ("\n... (truncated)" if len(code_lines) > 12 else "")
        
        retrieved_chunks_info.append({
            "file": metadata['file_path'],
            "symbol": metadata['symbol_name'],
            "type": metadata['type'],
            "preview": preview_code,
            "full_code": code_chunk
        })

    # 2. Generate
    context_text = "\n\n---\n\n".join(contexts)
    
    messages = [
        {
            "role": "system",
            "content": "You are a professional code summarizer. Read the user's code context and directly answer their question explaining the code. Do not write tests."
        },
        {
            "role": "user",
            "content": f"CODE CONTEXT:\n{context_text[:1500]}\n\nQUESTION: {user_query}"
        }
    ]
    
    try:
        gen_start = time.time()
        response = generator(messages, max_new_tokens=800, do_sample=True, temperature=0.3, repetition_penalty=1.15)
        explanation = response[0]['generated_text'][-1]['content'].strip()
        gen_time = time.time() - gen_start
    except Exception as e:
        explanation = f"[Error generating explanation]: {str(e)}"
        gen_time = 0.0

    total_time = time.time() - global_start

    return jsonify({
        "explanation": explanation,
        "chunks": retrieved_chunks_info,
        "metrics": {
            "repo_name": active_collection_name,
            "total_chunks": total_repo_chunks,
            "retrieval_time_ms": round(retrieval_time * 1000, 2),
            "generation_time_s": round(gen_time, 2),
            "total_response_time_s": round(total_time, 2)
        }
    })

@app.route("/api/index_repo", methods=["POST"])
def api_index_repo():
    global active_collection_name
    
    data = request.json
    repo_url = data.get("repo_url", "").strip()
    
    if not repo_url:
        return jsonify({"error": "Missing GitHub repository URL"}), 400
        
    try:
        # Runs our dynamic scraper, builds ASTs, injects to Chroma, returns safe collection ID
        new_name = indexer.process_repository(repo_url, embedding_model, client)
        active_collection_name = new_name
        return jsonify({"success": True, "message": f"Successfully indexed repository: {new_name}", "collection_name": new_name})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/explain_snippet", methods=["POST"])
def explain_snippet_api():
    data = request.json
    snippet_code = data.get("code", "")
    original_query = data.get("query", "")
    
    if not snippet_code or not original_query:
        return jsonify({"error": "Missing code or query"}), 400

    messages = [
        {
            "role": "system",
            "content": "You are a specialized code explainer. Explain precisely what the provided code snippet does, and explicitly describe how it answers or relates to the user's original question."
        },
        {
            "role": "user",
            "content": f"USER'S QUESTION: {original_query}\n\nCODE SNIPPET:\n{snippet_code[:1500]}\n\nExplain this code step-by-step and tell me how it relates to my question."
        }
    ]
    
    try:
        response = generator(messages, max_new_tokens=600, do_sample=True, temperature=0.3, repetition_penalty=1.15)
        explanation = response[0]['generated_text'][-1]['content'].strip()
    except Exception as e:
        explanation = f"[Error generating snippet explanation]: {str(e)}"

    return jsonify({"explanation": explanation})

if __name__ == "__main__":
    print("\n✅ API and UI Web Server running at http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5000)
