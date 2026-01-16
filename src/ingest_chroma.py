"""CLI to chunk, embed and index documents into ChromaDB using project helpers.

Usage:
    python -m src.ingest_chroma --input-dir docs/ --collection my_docs --persist data/chroma
"""
import argparse
import os
from pathlib import Path
from tqdm import tqdm
import numpy as np

from .file_handler import chunk_text_semantic, extract_pages_from_pdf, extract_text_from_pptx, extract_text_from_docx
from .embeddings_utils import compute_embeddings, normalize_embeddings
from .chroma_store import init_client, get_or_create_collection, add_embeddings


def gather_texts_from_dir(input_dir: str, max_tokens: int = 300, overlap_sentences: int = 2):
    patterns = ["**/*.pdf", "**/*.txt", "**/*.md", "**/*.pptx", "**/*.docx"]
    files = []
    for p in patterns:
        files.extend(list(Path(input_dir).glob(p)))

    docs = []
    metas = []
    for file_path in files:
        ext = file_path.suffix.lower()
        pages = []
        try:
            if ext == ".pdf":
                pages = extract_pages_from_pdf(str(file_path))
            elif ext in [".txt", ".md"]:
                with open(file_path, "r", encoding="utf-8") as fh:
                    text = fh.read()
                pages = [(1, text)]
            elif ext == ".pptx":
                text = extract_text_from_pptx(str(file_path))
                pages = [(1, text)]
            elif ext == ".docx":
                try:
                    text = extract_text_from_docx(str(file_path))
                    pages = [(1, text)]
                except Exception:
                    pages = []
            else:
                pages = []
        except Exception:
            pages = []

        for page_number, page_text in pages:
            if not page_text:
                continue
            try:
                chunks = chunk_text_semantic(page_text, max_tokens=max_tokens, overlap_sentences=overlap_sentences)
            except Exception:
                continue
            for i, chunk in enumerate(chunks):
                docs.append(chunk)
                metas.append({"source": str(file_path), "page": page_number, "chunk_id": i})

    return docs, metas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--collection", default="default")
    parser.add_argument("--persist", default=None, help="Optional Chroma persist directory")
    parser.add_argument("--model", default="nomic-ai/nomic-embed-text-v1")
    args = parser.parse_args()

    docs, metas = gather_texts_from_dir(args.input_dir)
    if not docs:
        print("No documents found to index")
        return

    print(f"Computing embeddings for {len(docs)} chunks...")
    embs = compute_embeddings(docs, model_name=args.model, batch_size=32)
    embs = normalize_embeddings(embs)

    client = init_client(args.persist)
    coll = get_or_create_collection(client, args.collection)

    ids = [f"{i}" for i in range(len(docs))]
    add_embeddings(coll, ids, embs, metadatas=metas, documents=docs)
    if args.persist:
        try:
            client.persist()
        except Exception:
            pass

    print(f"Indexed {len(docs)} chunks into Chroma collection '{args.collection}'")


if __name__ == "__main__":
    main()
