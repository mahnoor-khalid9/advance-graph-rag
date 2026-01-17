import os
import shutil
import torch
import numpy as np
import faiss
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel

# Assuming these are your local utility modules
from .file_handler import (
    extract_pages_from_pdf, extract_text_from_pptx, 
    chunk_text_semantic, fetch_and_extract, extract_text_from_docx
)
from .embeddings_utils import (
    save_faiss_index, save_metadata, normalize_embeddings, 
    add_embeddings_to_index, append_metadata, load_metadata
)

class EmbeddingManager:
    """Manages model lifecycle and batch embedding logic."""
    _instance = None
    _model = None

    @classmethod
    def get_model(cls, model_name: str):
        if cls._model is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                # Optimized for 2026: Direct SentenceTransformer load
                cls._model = SentenceTransformer(model_name, device=device, trust_remote_code=True)
            except Exception:
                # Fallback to standard HF pooling if needed
                cls._model = model_name 
        return cls._model

    @staticmethod
    def embed(texts: List[str], model_name: str) -> np.ndarray:
        model = EmbeddingManager.get_model(model_name)
        if isinstance(model, SentenceTransformer):
            emb = model.encode(texts, batch_size=32, convert_to_numpy=True)
        else:
            # Re-implementing your fallback logic here if the class is just a string
            emb = _fallback_hf_embed(texts, model_name)
        return normalize_embeddings(emb.astype('float32'))

def _fallback_hf_embed(texts, model_name):
    # Load tokenizer normally
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=True)
    
    # UPDATE: Use device_map="auto" instead of .to(device), This automatically handles multi-GPU or CPU offloading
    model = AutoModel.from_pretrained(
        model_name, 
        trust_remote_code=True, 
        device_map="auto" 
    )
    
    # IMPORTANT: We must move inputs to the same device as the model's first layer,  Since 'auto' shards the model, we use model.device to find the entry point
    toks = tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(model.device)
    with torch.no_grad():
        out = model(**toks)
        mask = toks["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
        mean_pooled = (out.last_hidden_state * mask).sum(1) / torch.clamp(mask.sum(1), min=1e-9)
    return mean_pooled.cpu().numpy()


def extract_content(file_path: Path) -> List[Tuple[int, str]]:
    """Safe unified extraction for parallel execution."""
    ext = file_path.suffix.lower()
    try:
        if ext == ".pdf": return extract_pages_from_pdf(str(file_path))
        if ext in [".txt", ".md", ".html", ".htm"]: return [(1, file_path.read_text(encoding="utf-8"))]
        if ext == ".pptx": return [(1, extract_text_from_pptx(str(file_path)))]
        if ext == ".docx": return [(1, extract_text_from_docx(str(file_path)))]
    except Exception: pass
    return []

def ingest_files(input_dir: str, output_dir: str, model_name: str = "nomic-ai/nomic-embed-text-v1", max_tokens: int = 400, overlap_sentences: int = 2, urls_file: str = None):
    input_path = Path(input_dir)
    patterns = ["**/*.pdf", "**/*.txt", "**/*.md", "**/*.pptx", "**/*.docx", "**/*.html", "**/*.htm"]
    files = [f for p in patterns for f in input_path.glob(p)]

    all_chunks, all_metas = [], []

    # 1. Parallel local file extraction
    with ProcessPoolExecutor() as executor:
        file_results = list(tqdm(executor.map(extract_content, files), total=len(files), desc="Reading files"))

    for file_path, pages in zip(files, file_results):
        for page_num, text in pages:
            if not text: continue
            chunks = chunk_text_semantic(text, max_tokens=max_tokens, overlap_sentences=overlap_sentences)
            for i, chunk in enumerate(chunks):
                all_metas.append({"source": str(file_path), "page": page_num, "chunk_id": i, "text": chunk})
                all_chunks.append(chunk)

    # 2. Sequential URL processing
    if urls_file and os.path.exists(urls_file):
        urls = [line.strip() for line in open(urls_file) if line.strip()]
        for url in tqdm(urls, desc="Fetching URLs"):
            text = fetch_and_extract(url)
            if not text: continue
            chunks = chunk_text_semantic(text, max_tokens=max_tokens, overlap_sentences=overlap_sentences)
            for i, chunk in enumerate(chunks):
                all_metas.append({"source": url, "chunk_id": i, "text": chunk})
                all_chunks.append(chunk)

    if not all_chunks: return print("No content found.")

    # 3. Optimized Embedding and Indexing
    embeddings = EmbeddingManager.embed(all_chunks, model_name)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    os.makedirs(output_dir, exist_ok=True)
    save_faiss_index(index, os.path.join(output_dir, "faiss.index"))
    save_metadata(all_metas, os.path.join(output_dir, "meta.pkl"))

def append_file(file_path: str, model_name: str, index_path: str, meta_path: str, force: bool = False, max_tokens: int = 400, overlap_sentences: int = 2):
    p = Path(file_path)
    
    # Check if already indexed
    if not force and os.path.exists(meta_path):
        existing = load_metadata(meta_path)
        if any(m.get("source") == str(p) for m in existing):
            return {"indexed_chunks": 0, "skipped": True}

    pages = extract_content(p)
    if not pages: return {"indexed_chunks": 0, "error": "Extraction failed"}

    chunks, metas = [], []
    for page_num, text in pages:
        page_chunks = chunk_text_semantic(text, max_tokens=max_tokens, overlap_sentences=overlap_sentences)
        for i, c in enumerate(page_chunks):
            metas.append({"source": str(p), "page": page_num, "chunk_id": i, "text": c})
            chunks.append(c)

    logging.info(f"Indexing {len(chunks)} chunks and metadata {len(metas)}.")
    embeddings = EmbeddingManager.embed(chunks, model_name)
    add_embeddings_to_index(index_path, embeddings)
    append_metadata(meta_path, metas)

    logging.info(f"Appended file {file_path} to index and metadata.")
    return {"indexed_chunks": len(chunks)}

def upload_and_index_session(file_paths: list, model_name: str = "nomic-ai/nomic-embed-text-v1",  max_tokens: int = 400, overlap_sentences: int = 2,):
    upload_root = Path("data/uploads") / datetime.now().strftime("%Y%m%d_%H%M%S")
    upload_root.mkdir(parents=True, exist_ok=True)
    
    idx_path, meta_path = str(upload_root / "faiss.index"), str(upload_root / "meta.pkl")
    total = 0
    
    for src in file_paths:
        dest = upload_root / Path(src).name
        shutil.copy(src, dest)
        res = append_file(str(dest), model_name, idx_path, meta_path, force=True, max_tokens=max_tokens, overlap_sentences=overlap_sentences)
        total += res.get("indexed_chunks", 0)

    logging.info(f"Session created at {upload_root}. Total chunks: {total}")
    return str(upload_root), total

if __name__ == "__main__":
    # Add your argparse logic here if needed
    pass