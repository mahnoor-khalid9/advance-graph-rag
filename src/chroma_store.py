"""Simple ChromaDB helpers: create/load collection, add/query embeddings.

This module provides optional Chroma support. `chromadb` is an optional dependency;
if it's not installed the functions will raise informative errors.
"""
from typing import List, Optional
import numpy as np

try:
    import chromadb
    from chromadb.config import Settings
except Exception:
    chromadb = None
    Settings = None


def _ensure_chromadb():
    if chromadb is None:
        raise RuntimeError("chromadb is not installed. Install with: pip install chromadb")


def init_client(persist_directory: Optional[str] = None):
    _ensure_chromadb()
    settings = {}
    if persist_directory:
        # use duckdb+parquet persistence by default if provided
        settings = {"chroma_db_impl": "duckdb+parquet", "persist_directory": persist_directory}
        client = chromadb.Client(Settings(**settings))
    else:
        client = chromadb.Client()
    return client


def get_or_create_collection(client, name: str, metadata: Optional[dict] = None):
    _ensure_chromadb()
    try:
        return client.get_collection(name=name)
    except Exception:
        return client.create_collection(name=name, metadata=metadata or {})


def add_embeddings(collection, ids: List[str], embeddings: np.ndarray, metadatas: Optional[List[dict]] = None, documents: Optional[List[str]] = None):
    """Add vectors and optional metadata/documents to a Chroma collection.
    `embeddings` should be a 2D numpy array.
    """
    _ensure_chromadb()
    if embeddings is None or len(embeddings) == 0:
        return
    embs = embeddings.astype('float32').tolist()
    ids = [str(i) for i in ids]
    collection.add(ids=ids, embeddings=embs, metadatas=metadatas or [{} for _ in ids], documents=documents or [None for _ in ids])


def query(collection, query_embeddings: np.ndarray, top_k: int = 5, include: Optional[List[str]] = None):
    _ensure_chromadb()
    if query_embeddings is None or len(query_embeddings) == 0:
        return []
    q = query_embeddings.astype('float32').tolist()
    include = include or ["metadatas", "documents", "distances", "ids"]
    res = collection.query(query_embeddings=q, n_results=top_k, include=include)
    return res
