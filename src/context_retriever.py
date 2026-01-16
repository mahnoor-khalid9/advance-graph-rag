import argparse
import numpy as np
from sentence_transformers import SentenceTransformer
from .embeddings_utils import load_faiss_index, load_metadata, normalize_embeddings
from pathlib import Path

def query_index(index_path: str, meta_path: str, query: str, top_k: int = 10, model_name: str = "nomic-ai/nomic-embed-text-v1"):
    index = load_faiss_index(index_path)
    meta = load_metadata(meta_path)

    # load embedding model (use trust_remote_code for some community models)
    model = SentenceTransformer(model_name, trust_remote_code=True)

    q_emb = model.encode([query]).astype('float32')
    q_emb = normalize_embeddings(q_emb)

    # sanity check: embedding dim must match index dim to avoid faiss assertion
    try:
        idx_dim = getattr(index, 'd', None)
    except Exception:
        idx_dim = None
    q_dim = q_emb.shape[1]
    if idx_dim is not None and idx_dim != q_dim:
        raise ValueError(
            f"Embedding dimension mismatch: index dim={idx_dim} vs query embedding dim={q_dim}.\n"
            "Rebuild the FAISS index with the same embedding model you use for queries.\n"
            "Example: run the ingest script with the embedding model you want, e.g.:\n"
            "  python -m src.embeddings ingest_files --input-dir data/papers --output-dir data --model nomic-ai/nomic-embed-text-v1\n"
            "Or set the query embedding model to the one used when the index was created."
        )

    D, I = index.search(q_emb, top_k)
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0:
            continue
        item = meta[idx]
        results.append({
            "score": float(score),
            "text": item.get("text"),
            "source": item.get("source"),
            "page": item.get("page"),
            "chunk_id": item.get("chunk_id"),
        })
    return results


def retrieve_contexts(index_path: str, meta_path: str, query: str, k: int = 5, return_with_sources: bool = False):
    """Higher-level retrieval that mirrors the previous helper used by the UI.

    It tries the provided index first, and if missing falls back to the latest
    session under `data/uploads/` like the UI expects. Returns either a list
    of text strings (default) or the raw result dicts when `return_with_sources` is True.
    """
    try:
        results = query_index(index_path, meta_path, query, top_k=k)
    except Exception:
        uploads = Path("data/uploads")
        if not uploads.exists():
            return [] if not return_with_sources else []
        sessions = [p for p in uploads.iterdir() if p.is_dir()]
        if not sessions:
            return [] if not return_with_sources else []
        latest = sorted(sessions)[-1]
        session_index = latest / "faiss.index"
        session_meta = latest / "meta.pkl"
        if not session_index.exists() or not session_meta.exists():
            return [] if not return_with_sources else []
        try:
            results = query_index(str(session_index), str(session_meta), query, top_k=k)
        except Exception:
            return [] if not return_with_sources else []

    if return_with_sources:
        return results

    return [r["text"] for r in results
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    res = query_index(args.index, args.meta, args.query, top_k=args.k)
    for i, r in enumerate(res, 1):
        src = r.get('source', 'unknown')
        page = r.get('page')
        chunk = r.get('chunk_id')
        print(f"Result {i} | score={r['score']:.4f} | source={src} | page={page} | chunk={chunk}")
        print(r['text'][:1000])
        print("---")


if __name__ == "__main__":
    main()
