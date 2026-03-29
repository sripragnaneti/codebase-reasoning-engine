import os
import ast
import json
import hashlib
import subprocess
import shutil
import chromadb

EXCLUDED_FOLDERS = ["tests", "migrations", "venv", "__pycache__", ".git", "node_modules", "dist", "build"]

def should_exclude(path):
    parts = path.split(os.sep)
    return any(folder in parts for folder in EXCLUDED_FOLDERS)

def extract_chunks_from_file(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            source = f.read()
    except Exception:
        return []

    try:
        tree = ast.parse(source)
    except Exception:
        return []

    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append(node.module)

    chunks = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            chunk_code = ast.get_source_segment(source, node)
            if chunk_code:
                chunks.append({
                    "file_path": file_path,
                    "symbol_name": node.name,
                    "type": type(node).__name__,
                    "imports": imports,
                    "code": chunk_code
                })

    return chunks

def extract_chunks_from_js(file_path):
    """AST-free lightweight brace-depth parser for JS/TS."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception:
        return []

    import re
    chunks = []
    current_chunk = []
    brace_depth = 0
    symbol_name = "Global_Scope"
    type_name = "Module"

    for line in lines:
        # Detect top-level declarations
        if brace_depth == 0 and any(kw in line for kw in ["function ", "class ", "const ", "let "]):
            match = re.search(r'(?:function|class|const|let)\s+([a-zA-Z0-9_\$]+)', line)
            if match:
                if current_chunk:
                    code = "".join(current_chunk).strip()
                    if len(code) > 10:
                        chunks.append({
                            "file_path": file_path,
                            "symbol_name": symbol_name,
                            "type": type_name,
                            "imports": [],
                            "code": code
                        })
                
                symbol_name = match.group(1)
                type_name = "Class" if "class " in line else "Function/Variable"
                current_chunk = []

        brace_depth += line.count('{') - line.count('}')
        if brace_depth < 0:
            brace_depth = 0
            
        current_chunk.append(line)

    if current_chunk:
        code = "".join(current_chunk).strip()
        if len(code) > 10:
            chunks.append({
                "file_path": file_path,
                "symbol_name": symbol_name,
                "type": type_name,
                "imports": [],
                "code": code
            })

    return chunks

def process_repository(repo_url, embedding_model, chroma_client):
    """
    Clones a GitHub repository, parses it, generates embeddings, and saves it to a unique Chroma collection.
    Returns the collection name to be queried.
    """
    import time
    repo_name = repo_url.rstrip("/").split("/")[-1].replace(".git", "")
    # Make names safe for Chroma (only alphanumeric and underscores)
    safe_repo_name = "".join(c if c.isalnum() else "_" for c in repo_name)
    
    timestamp = int(time.time())
    target_dir = os.path.join(os.getcwd(), "repos", f"{safe_repo_name}_{timestamp}")
    
    # Clone Repository into a guaranteed fresh path
    print(f"Cloning {repo_url} into {target_dir}...")
    subprocess.run(["git", "clone", repo_url, target_dir], check=True)
    
    # Extract AST Chunks
    print("Extracting code chunks natively...")
    all_chunks = []
    for root, dirs, files in os.walk(target_dir):
        if should_exclude(root):
            continue
        for file in files:
            file_path = os.path.join(root, file)
            if file.endswith(".py"):
                all_chunks.extend(extract_chunks_from_file(file_path))
            elif file.endswith((".js", ".jsx", ".ts", ".tsx")):
                all_chunks.extend(extract_chunks_from_js(file_path))
                
    if not all_chunks:
        raise ValueError("No valid Python or JS/TS code blocks found in this repository.")

    # Prepare Documents
    print("Preparing texts and unique IDs...")
    documents = []
    metadatas = []
    ids = []
    seen_ids = set()

    for i, chunk in enumerate(all_chunks):
        # Create text to embed
        embedding_text = f"File: {chunk['file_path']}\nSymbol: {chunk['symbol_name']}\nType: {chunk['type']}\nImports: {', '.join(chunk['imports'])}\nCode:\n{chunk['code']}"
        
        # Unique ID hash
        raw_id = hashlib.md5((chunk['file_path'] + chunk['symbol_name']).encode()).hexdigest()
        chunk_id = raw_id
        while chunk_id in seen_ids:
            chunk_id = f"{raw_id}_{i}"
        seen_ids.add(chunk_id)
        
        # Clean file path for display
        display_path = chunk['file_path'].replace(target_dir, "").lstrip("\\/")

        documents.append(embedding_text)
        metadatas.append({
            "file_path": display_path,
            "symbol_name": chunk["symbol_name"],
            "type": chunk["type"]
        })
        ids.append(chunk_id)

    # Recreate Collection
    print(f"Embedding and Saving {len(documents)} chunks to Vector DB...")
    
    try:
        chroma_client.delete_collection(name=safe_repo_name)
        print(f"Deleted old collection for {safe_repo_name}.")
    except Exception:
        pass
        
    collection = chroma_client.create_collection(name=safe_repo_name)
    
    embeddings = embedding_model.encode(documents).tolist()
    
    collection.add(
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )
    
    return safe_repo_name
