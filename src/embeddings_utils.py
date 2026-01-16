import os
import pickle
import faiss
import numpy as np
from typing import List

# optional heavy imports for embedding computation
try:
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer, AutoModel
    import torch
except Exception:
    SentenceTransformer = None
    AutoTokenizer = None
    AutoModel = None
    torch = None


def save_faiss_index(index: faiss.Index, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    faiss.write_index(index, path)


def load_faiss_index(path: str) -> faiss.Index:
    return faiss.read_index(path)


def index_exists(path: str) -> bool:
    return os.path.exists(path)


def add_embeddings_to_index(index_path: str, embeddings: np.ndarray):
    """Load existing index at index_path (if present) and add embeddings; otherwise create and save a new index."""
    embeddings = embeddings.astype('float32')
    dim = embeddings.shape[1]
    if index_exists(index_path):
        idx = load_faiss_index(index_path)
        # basic check: if index ntotal is 0, ok; else ensure dim matches
        try:
            existing_d = idx.d
        except Exception:
            # fallback: assume compatible
            existing_d = dim
        if existing_d != dim:
            raise ValueError(f"Embedding dimension mismatch: index dim={existing_d} vs embeddings dim={dim}")
        idx.add(embeddings)
    else:
        idx = faiss.IndexFlatIP(dim)
        idx.add(embeddings)

    save_faiss_index(idx, index_path)


def append_metadata(meta_path: str, new_meta: list):
    if os.path.exists(meta_path):
        try:
            existing = load_metadata(meta_path)
        except Exception:
            existing = []
    else:
        existing = []
    existing.extend(new_meta)
    save_metadata(existing, meta_path)


def save_metadata(meta: list, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(meta, f)


def load_metadata(path: str) -> list:
    with open(path, "rb") as f:
        return pickle.load(f)


def normalize_embeddings(vectors: np.ndarray) -> np.ndarray:
    # normalize to unit length for cosine similarity using inner product
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return vectors / norms


def compute_embeddings(texts: List[str], model_name: str = "nomic-ai/nomic-embed-text-v1", batch_size: int = 32) -> np.ndarray:
    """Compute embeddings for a list of texts.
    Tries `sentence-transformers` first, then falls back to HF AutoModel mean pooling.
    Returns a float32 numpy array.
    """
    if len(texts) == 0:
        return np.zeros((0, 0), dtype='float32')

    # SentenceTransformer path
    if SentenceTransformer is not None:
        try:
            model = SentenceTransformer(model_name)
            emb = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            return emb.astype('float32')
        except Exception:
            pass

    # Fallback to HF AutoModel mean pooling
    if AutoTokenizer is None or AutoModel is None or torch is None:
        raise RuntimeError("No suitable embedding backend available. Install 'sentence-transformers' or 'transformers' + 'torch'.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        model_hf = AutoModel.from_pretrained(model_name).to(device)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        model_hf = AutoModel.from_pretrained(model_name, trust_remote_code=True).to(device)

    all_emb = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        toks = tokenizer(batch, return_tensors="pt", padding=True, truncation=True)
        input_ids = toks["input_ids"].to(device)
        attention_mask = toks["attention_mask"].to(device)
        with torch.no_grad():
            out = model_hf(input_ids=input_ids, attention_mask=attention_mask)
            last = out.last_hidden_state
            mask = attention_mask.unsqueeze(-1).expand(last.size()).float()
            summed = (last * mask).sum(1)
            counts = mask.sum(1)
            mean_pooled = summed / torch.clamp(counts, min=1e-9)
            emb_batch = mean_pooled.cpu().numpy()
            all_emb.append(emb_batch.astype('float32'))

    return np.vstack(all_emb)
