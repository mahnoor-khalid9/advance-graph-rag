---
title: Advance MultiDoc RAG
emoji: 📚
colorFrom: gray
colorTo: indigo
sdk: gradio
sdk_version: "4.44.0"
python_version: "3.10"
app_file: app.py
pinned: false
---

# Advance RAG Architect

This repository provides a minimal, runnable scaffold for a Retrieval-Augmented Generation (RAG) pipeline for general documents (PDFs, text, word, etc.).

Quick start

1. Create a Python environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\\Scripts\\activate on Windows (PowerShell: .venv\\Scripts\\Activate.ps1)
pip install -r requirements.txt
```

2. Ingest documents (place files in `docs/` or `papers/`):

```bash
python src/ingest.py --input-dir docs --output-dir data
```

3. Query the vector store:

```bash
python src/query.py --index data/faiss.index --meta data/meta.pkl --query "Explain the main contribution"
```

4. Run the Gradio demo (optional):

```bash
python src/serve_gradio.py
```

Notes on models and Ollama

- Hugging Face: recommended encoder model for embeddings is `all-MiniLM-L6-v2` (already default). For generation use larger causal models such as `gpt2-xl` or an LLaMA-family HF repo model — check memory requirements.
- Ollama: if you use Ollama locally you can switch the Gradio backend to `ollama` and set a model name available in your Ollama installation. Ensure the `ollama` CLI is installed and the model is pulled locally.

Windows tips

- Activate virtualenv in PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

- If `faiss-cpu` fails to install on Windows, consider using `pip install faiss-cpu --no-binary :all:` or use WSL/conda where FAISS packages are more stable.

Troubleshooting

- If generation fails with HF models due to GPU memory, set the environment variable `USE_GPU=0` (default) or `USE_GPU=1` to enable GPU. For CPU-only machines, keep `USE_GPU=0`.
- For Ollama, ensure `ollama` is on PATH and the model name passed to the app matches a local Ollama model.
- For Hugging Face Spaces / remote-hosted deployments, set `DEPLOYMENT_MODE=space` (or `USE_HF_INFERENCE=1`) and provide `HF_TOKEN` via Secrets to use the Hugging Face Inference API for generation.

Files

- [src/ingest.py](src/ingest.py): PDF ingestion, chunking, embeddings, FAISS index build.
- [src/query.py](src/query.py): Query CLI for the FAISS index.
- [src/vectorstore.py](src/vectorstore.py): helper save/load utilities for FAISS and metadata.
- [requirements.txt](requirements.txt): required Python packages.

Notes

- This scaffold uses `sentence-transformers` + `faiss-cpu` to avoid external APIs. For production, consider managed vector DBs and an LLM integration.
