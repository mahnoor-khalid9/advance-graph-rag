---
title: Advance Multidoc Rag
emoji: 📚
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.44.1
python_version: '3.10'
app_file: app.py
pinned: false
---
# 🏗️ Advanced RAG Architect 2026

**Retrieval-Augmented Generation with Hierarchical Graph-Vector Intelligence.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Gradio-UI](https://img.shields.io/badge/UI-Gradio-green.svg)](#-quick-start)

The **Advanced RAG Architect** is a cutting-edge implementation of **GraphRAG**. Unlike standard RAG systems that rely solely on flat text snippets, this architect builds a **Hierarchical Knowledge Graph** from your data. It enables the model to reason across "communities" of information, providing both granular details and high-level thematic summaries.

---

## 🌟 Key Features

* **Hybrid Retrieval Layer**: Merges semantic vector search (FAISS) with structured Knowledge Graph traversal.
* **Hierarchical Community Summaries**: Uses the **Louvain Method** to cluster entities and generate global thematic reports via LLM.
* **Smart Source Compression**: Cleanly formats references (e.g., `Pages: 1-5, 8`) to improve UI readability.
* **Multi-Backend Support**: Native integration for **Hugging Face Inference API** and local **Ollama** instances.

---

## 🛠️ Architecture

The system utilizes a dual-pathway indexing and retrieval strategy:



### The GraphRAG Workflow:
1.  **Ingestion**: Documents are parsed and split into semantic chunks.
2.  **Indexing**: Chunks are embedded in a vector store, while entities/triples are extracted into a `NetworkX` graph.
3.  **Hierarchical Clustering**: Entities are grouped into hierarchical "communities" representing different granularities of topics.
4.  **Querying**: The system performs a hybrid lookup, combining specific local context with global community themes to generate a comprehensive answer.

---

## 🚀 Quick Start

### 1. Installation
Ensure you have Python 3.10+ installed.

```bash
git clone [https://github.com/mahnoor-khalid9/advance-multidoc-rag.git](https://github.com/mahnoor-khalid9/advance-multidoc-rag.git)
cd advance-multidoc-rag
pip install -r requirements.txt
```

### 2. Environment Setup
Add your API keys to a .env file at the root of your project:
```bash
HF_TOKEN=your_hugging_face_token_here
```

### 3. Launch
To start the application, run the following command in your terminal:

```bash
python app.py
```


## 📂 Project Structure
<details> <summary><b>View Directory Map</b></summary>

├── app.py                # Main Gradio Interface & Ingestion Orchestrator
├── requirements.txt      # Dependency list
├── data/                 # Persistent storage (Vector DB & Graph PKL)
└── src/
    ├── embeddings.py     # FAISS & Semantic chunking logic
    ├── graph_index.py    # Hierarchical clustering & Graph management
    ├── context_retriever.py # Hybrid search implementation
    ├── serve_utils.py    # Formatting & Logic utilities
    └── llm.py            # API & Local model wrappers


</details>

## 📈 Technical Details
- Graph Engine: NetworkX
- Community Detection: Louvain Method
- Vector Engine: FAISS
- Embeddings: nomic-embed-text-v1
- Generation: Mistral-7B-Instruct-v0.2


## 📜 License
Distributed under the MIT License. See the LICENSE file for more information.

## 💡 Tips for Your GitHub Repository
Add a LICENSE file: GitHub can automatically generate an MIT License for you when you create the repository.
Visual Documentation: I recommend adding a screenshot of your Gradio interface here. You can use ![App Screenshot](./assets/screenshot.png) to display it.
Video Tutorial: The link below explains the core "GraphRAG" concept that makes your 2026 Architect version so powerful.
Would you like me to help you generate the code for a specific LICENSE file or perhaps a CONTRIBUTING.md guide?

