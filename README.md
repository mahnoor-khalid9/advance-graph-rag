---
title:  🏗️ ContextMap: A Hybrid Graph-Vector RAG Architect
emoji: 📚
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.44.1
python_version: '3.10'
app_file: app.py
pinned: false
---


# 🏗️ ContextMap: A Hybrid Graph-Vector RAG Architect

**Hierarchical Graph-Vector RAG**
*An experimental research synthesis engine for mapping latent connections in large document corpora*

---

## 📖 Overview

**ContextMap** is an experimental exploration of the *retrieval* side of Retrieval-Augmented Generation (RAG).
While traditional RAG systems treat documents as flat chunks of text, ContextMap models a corpus as a **structured web of ideas**, enabling movement from fine-grained evidence to high-level thematic understanding.

By combining **Hierarchical Chunking**, **Atomic Triplet Extraction**, and **Graph Community Detection**, ContextMap can answer questions ranging from:

* *“What does this sentence mean?”*
  to
* *“What are the dominant themes and conflicts across a thousand pages?”*

---

## 🧠 Core Idea

> **Documents are not lists. They are graphs.**

ContextMap builds a **hybrid Graph + Vector representation** of knowledge, allowing semantic retrieval and symbolic reasoning to work together.

---

## 🛠️ Under-the-Hood Mechanics

### 1️⃣ Hierarchical Chunking & Ingestion

Instead of naïve character-based splitting, ContextMap uses a **Parent–Child hierarchy**:

* **Parent Chunks**
  Large logical sections that preserve narrative and contextual coherence.

* **Child Chunks**
  Fine-grained text units indexed in FAISS for high-precision vector search.

**Multi-format parsing support**:

* PDF (page-aware)
* PPTX (slide hierarchy preserved)
* DOCX
* TXT

---

### 2️⃣ Knowledge Graph & Triplet Extraction

Raw prose is transformed into a **NetworkX knowledge graph**:

* **Subject–Predicate–Object Triplets**
  Example:
  `Author A → challenges → Theory B`

* **Semantic Proximity Edges**
  If two nodes exceed a cosine similarity threshold (`> 0.82`) in the FAISS embedding space, a *semantic bridge* is created.

This produces a graph that encodes both **explicit relationships** and **latent semantic structure**.

---

### 3️⃣ Community Detection (Louvain Method)

To solve the *global context problem*, ContextMap applies **Louvain community detection**:

* Graph nodes are clustered into **thematic communities**
* Each community represents a coherent conceptual region of the corpus
* An LLM synthesizes summaries at the cluster level

This enables queries like:

> *“What are the major tensions or schools of thought in this dataset?”*

---

## 🚀 Getting Started

### 🔧 Requirements

* Python **3.10+**
* One of the following inference backends:

  * **Ollama** (local, privacy-first)
  * **Hugging Face Inference API** (cloud-based)

---

### 📦 Installation

```bash
git clone https://github.com/mahnoor-khalid9/advance-graph-rag.git
cd advance-graph-rag
pip install -r requirements.txt
```

---

### ⚙️ Backend Configuration

ContextMap supports easy backend switching via configuration flags.

```python
# config.py
BACKEND_TYPE = "ollama"   # Options: "HF_API", "OLLAMA"
MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"
EMBED_MODEL = "nomic-ai/nomic-embed-text-v1
```

This allows you to trade off **speed**, **privacy**, and **hardware constraints** with minimal friction.

---

## 🔍 The “Learning Lab” Log

This project surfaced several non-obvious engineering challenges:

### 🧩 Metadata Desynchronization

A critical bug emerged where FAISS vectors and Pickle-based metadata drifted out of sync due to stacked binary objects.

**Solution**:
Implemented a **recursive stream loader**, ensuring every retrieved vector maps back to the correct document and page number.

---

### 📐 Similarity Thresholding

Extensive experimentation revealed:

* **Cosine similarity < 0.75** → Graph too sparse
* **Cosine similarity > 0.90** → Graph too noisy

✅ **Optimal balance at `0.82`**, preserving meaningful semantic bridges without over-connecting unrelated concepts.

---

## 📂 Project Structure

```text
advance-multidoc-rag
├── app.py                   # Main Gradio Interface & Ingestion Orchestrator
├── requirements.txt         # Dependency list
├── src/
│   ├── __init__.py          # Package initialization
│   ├── file_handler.py      # Multi-format parsing (PDF, PPTX, DOCX)
│   ├── embeddings.py        # Core FAISS & Vector logic
│   ├── embeddings_utils.py  # Utility functions for vector processing
│   ├── graph_index.py       # Knowledge Graph & Triplet Extraction logic
│   ├── context_retriever.py # Hybrid Graph-Vector search implementation
│   ├── llm.py               # Backend wrappers (Hugging Face / Ollama)
│   ├── infer.py             # Reasoning & Answer synthesis logic
│   └── serve_utils.py       # Citation formatting & UI helper functions
└── data/                    # Local storage for Vector DB & Graph PKLs
```

---

## 📜 License

Distributed under the **MIT License**.

---

## 🙏 Credits

Built as an experimental research project to deeply understand the **lower-level mechanics of Hierarchical Graph-Vector Intelligence** and the retrieval foundations of next-generation RAG systems.

---

*ContextMap is not just about finding answers — it’s about understanding how ideas connect.*
