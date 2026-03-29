# Codebase Reasoning Engine

A local Retrieval-Augmented Generation (RAG) tool for querying GitHub repositories. It clones repositories, indexes Python and JavaScript code, and allows you to ask natural language questions about the codebase. It runs entirely locally using `SmolLM2-360M-Instruct`.

## Features
* **Repository Indexing**: Index any public GitHub repository by providing its URL.
* **Local Inference**: Uses local LLMs and ChromaDB, running fully offline on CPU.
* **Code Explanations**: Ask questions about the codebase or get detailed explanations for specific code snippets.
* **Code Parsing**: Specifically parses and indexes `.py`, `.js`, `.jsx`, `.ts`, and `.tsx` files.

## Tech Stack
* **Backend**: Python, Flask
* **LLM**: `HuggingFaceTB/SmolLM2-360M-Instruct`
* **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
* **Vector DB**: `ChromaDB`

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/sripragnaneti/codebase-reasoning-engine.git
   cd codebase-reasoning-engine
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the application:
   ```bash
   python app.py
   ```
   *Note: On the first run, the necessary models will be downloaded.*

## Usage

1. Open `http://localhost:5000` in your browser.
2. Enter a GitHub repository URL and click **Index**.
3. Once indexed, you can ask questions about the codebase in the chat interface.
