import os
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import chromadb
from chromadb.config import Settings

# load embedding model (same model used during indexing)
model = SentenceTransformer("all-MiniLM-L6-v2")

# load local generative model (fully free, runs on your machine!)
print("Loading local generative reasoning model (SmolLM2)...")
generator = pipeline("text-generation", model="HuggingFaceTB/SmolLM2-360M-Instruct")

# initialize chroma client

client = chromadb.PersistentClient(path="./vector_db")
collection = client.get_collection(name="flasky_codebase")

print("Repository Query System Ready")
print("Type 'exit' to stop\n")

while True:

    query = input("\n[?] Enter your question about the repository: ")

    if not query.strip():
        continue

    if query.lower() == "exit":
        print("\nExiting System. Goodbye!")
        break
        
    print("\n" + "="*70)
    print(f"❓  QUESTION: {query}")
    print("="*70)
    print("\n🔍 Retrieving Related Code Chunks...\n")

    # convert query to embedding
    query_embedding = model.encode([query]).tolist()

    # retrieve relevant chunks
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=5
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    contexts = []
    seen_code = set()

    for i in range(len(documents)):
        metadata = metadatas[i]
        code_chunk = documents[i].strip()
        
        # Avoid duplicate overlapping chunks dominating context
        if code_chunk in seen_code:
            continue
        seen_code.add(code_chunk)

        # Stop after 3 unique chunks to avoid overwhelmingly massive terminals
        if len(seen_code) > 3:
            break

        print(f"--- 📁 CHUNK {len(seen_code)} ---")
        print(f"File: {metadata['file_path']} | Symbol: {metadata['symbol_name']} | Type: {metadata['type']}")
        print("Code Preview:")
        
        # Visually truncate code block in terminal so it doesn't span 5 pages
        code_lines = code_chunk.split('\n')
        if len(code_lines) > 10:
            preview_code = '\n'.join(code_lines[:10]) + "\n... (truncated for readability) ..."
        else:
            preview_code = code_chunk
            
        print(preview_code)
        print("-" * 50 + "\n")
        
        # Prepare context for the reasoning layer
        contexts.append(f"File: {metadata['file_path']} | Symbol: {metadata['symbol_name']}\n{code_chunk}")
        
    # ==========================================================
    # GENERATIVE REASONING LAYER
    # ==========================================================
    print("🤖 Thinking... Generating LLM Explanation...")
    
    context_text = "\n\n---\n\n".join(contexts)
    
    # Modern Local Chat Models MUST receive prompt instructions through a dictionary message array
    messages = [
        {
            "role": "system",
            "content": "You are a professional code summarizer. Your job is to read the user's code context and directly answer their question explaining the code. Do not write multiple choice tests."
        },
        {
            "role": "user",
            "content": f"CODE CONTEXT:\n{context_text[:1500]}\n\nQUESTION: {query}"
        }
    ]
    
    try:
        # Pass the formatted messages to automatically trigger the model's native chat layout
        response = generator(messages, max_new_tokens=250, do_sample=False)
        print("\n" + "="*70)
        print("🤖  AI EXPLANATION:")
        print("="*70 + "\n")
        # In modern pipelines using 'messages', the generated output is inside the last dictionary
        print(response[0]['generated_text'][-1]['content'].strip())
        print("\n" + "="*80)
    except Exception as e:
        print("\n[!] Could not generate local AI explanation.")
        print(f"Error details: {e}")
        print("\n" + "="*80)