import os
import ast
import json
import hashlib

EXCLUDED_FOLDERS = ["tests", "migrations", "venv", "__pycache__", ".git"]


def should_exclude(path):
    parts = path.split(os.sep)
    return any(folder in parts for folder in EXCLUDED_FOLDERS)

def extract_chunks_from_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        source = f.read()

    try:
        tree = ast.parse(source)
    except Exception:
        return []

    # Extract imports once per file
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

            chunks.append({
                "file_path": file_path,
                "symbol_name": node.name,
                "type": type(node).__name__,
                "imports": imports,
                "code": chunk_code
            })

    return chunks

    try:
        tree = ast.parse(source)
    except Exception:
        return []

    chunks = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            chunk_code = ast.get_source_segment(source, node)

            chunks.append({
                "file_path": file_path,
                "symbol_name": node.name,
                "type": type(node).__name__,
                "code": chunk_code
            })

    return chunks


def extract_repository_chunks(repo_path):
    all_chunks = []

    for root, dirs, files in os.walk(repo_path):

        print("Scanning:", root)  # DEBUG

        if should_exclude(root):
            continue

        for file in files:
            if file.endswith(".py"):
                file_path = os.path.join(root, file)
                print("Processing file:", file_path)  # DEBUG
                file_chunks = extract_chunks_from_file(file_path)
                all_chunks.extend(file_chunks)

    return all_chunks


def create_embedding_text(chunk):
    return f"""
File: {chunk['file_path']}
Symbol: {chunk['symbol_name']}
Type: {chunk['type']}
Imports: {", ".join(chunk['imports'])}

Code:
{chunk['code']}
"""

def generate_chunk_id(chunk):
    unique_string = (
        chunk["file_path"]
        + chunk["symbol_name"]
        + chunk["type"]
        + chunk["code"]
    )
    return hashlib.md5(unique_string.encode()).hexdigest()



import json

if __name__ == "__main__":
    repo_path = os.path.join(os.getcwd(), "flasky")
    chunks = extract_repository_chunks(repo_path)

    print(f"\nTotal extracted chunks: {len(chunks)}")

    processed_chunks = []

    for chunk in chunks:
        chunk_id = generate_chunk_id(chunk)
        embedding_text = create_embedding_text(chunk)

        processed_chunks.append({
            "id": chunk_id,
            "file_path": chunk["file_path"],
            "symbol_name": chunk["symbol_name"],
            "type": chunk["type"],
            "imports": chunk["imports"],
            "embedding_text": embedding_text
        })

    # Save to JSON
    with open("processed_chunks.json", "w", encoding="utf-8") as f:
        json.dump(processed_chunks, f, indent=2)

    print("Saved processed_chunks.json")