# RAG System — Project Summary

## Project Overview
This project is a compact Retrieval-Augmented Generation (RAG) scaffold built to ingest documents (PDFs, text, web pages), chunk and embed passages, index them with FAISS, retrieve and optionally rerank candidate passages, and generate evidence-based answers using causal LLMs. The demo exposes a simple Gradio UI for uploading files, indexing, querying, and returning answers with verifiable source filenames.

## Key Features
- PDF / TXT / PPTX ingestion, robust text extraction and semantic chunking
- Embeddings computed with `sentence-transformers` (configurable model)
- FAISS index storage and retrieval with metadata for each chunk (source file + chunk id)
- Optional reranking using cross-encoder or BGE-style models for improved answer relevance
- Generation via HF models or Ollama (backend selectable in UI)
- GPU-aware model loading (device_map, low_cpu_mem_usage, optional `bitsandbytes` 8-bit loads)
- Structured logging and source attribution for auditable answers

## Tech Stack
- Python, PyTorch
- sentence-transformers, transformers
- FAISS (faiss-cpu / faiss) for vector search
- Gradio for demo UI
- Optional: bitsandbytes, accelerate, Ollama (local)

## Architecture (high level)
1. Ingest: extract text from files, chunk for semantic boundaries
2. Embed: compute dense embeddings and normalize
3. Index: store vectors in FAISS and save per-chunk metadata (source, chunk_id, text)
4. Retrieve: nearest-neighbors search in FAISS, optional rerank by a cross-encoder
5. Generate: build a prompt with top contexts and generate using an LLM
6. Return: show answer and the source filename(s) that supported the answer

## How it works (short)
- `src/embeddings.py` — ingestion, chunking, embedding, index building and append helpers (now supports per-page PDF chunking with `page` metadata)
- `src/context_retriever.py` — FAISS retrieval with an easy fallback to session uploads (returns `page` and `chunk_id` in results)
- `src/llm.py` — model loading (HF / Ollama), GPU-aware configs and generation
- `src/serve_gradio.py` — Gradio UI and glue code that wires the pipeline together; shows source filenames and page numbers for each answer

## Quickstart (commands)
```bash
# Create environment and install deps
python -m venv .venv
.venv\Scripts\Activate.ps1  # Windows PowerShell
pip install -r requirements.txt

# Ingest PDFs into local index
python -m src.embeddings ingest_files --input-dir papers --output-dir data

# Run demo
python -m src.serve_gradio
```

Note: local virtual environments or temporary folders such as `.nev` are ignored by this project (`.gitignore`). Do not commit these to source control.

## Resume bullet (1 line)
- Built a full Retrieval-Augmented Generation demo (RAG Research-Paper Reader) using FAISS, SentenceTransformers, Hugging Face LLMs, and Gradio; implemented ingestion, semantic chunking, indexing, retrieval + reranking, GPU-aware model loading, and source attribution for auditable outputs.

## LinkedIn summary (short)
RAG Research-Paper Reader is a lightweight, reproducible RAG pipeline for scientific literature: ingest → embed → index → retrieve → rerank → generate. I built the end-to-end demo with a focus on auditable answers (source filenames), GPU-friendly model loading, and a simple Gradio interface for fast iteration and demos.

## Talking points / 3–4 sentence explanation (for interviews)
RAG Research-Paper Reader ingests PDFs, chunks passages, embeds them into a FAISS vector store, and retrieves relevant passages to condition a causal LLM's answer. I implemented cross-encoder reranking, GPU-aware HF model loading (device sharding and optional 8-bit quantization), and clear source attribution so each answer is verifiable. The system is packaged as a Gradio demo and includes logging and diagnostic outputs for debugging model load/usage. Engineering wins include robust indexing for session uploads and a modular separation between embedding, retrieval, reranking, and generation components.

## Demo & validation tips
- Index a small set of papers first and test queries to validate retrieval quality.
- Use `nvidia-smi` and the app logs to confirm GPU usage when loading large models.
- Try `cross-encoder/ms-marco-MiniLM-L-6-v2` as a fast reranker for improved precision.

---
If you'd like, I can add this summary to the `README.md`, format it as a PDF for your portfolio, or create a short one-page slide you can include with your resume. Tell me which you'd prefer.