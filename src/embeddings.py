import os
import argparse
from pathlib import Path
import shutil
from datetime import datetime
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
import torch
from bs4 import BeautifulSoup
import faiss

from .file_handler import extract_pages_from_pdf, extract_text_from_pptx, chunk_text_semantic, fetch_and_extract, extract_text_from_docx
from .embeddings_utils import save_faiss_index, load_faiss_index, save_metadata, normalize_embeddings, add_embeddings_to_index, append_metadata


def build_index(dim):
    # inner product on normalized vectors == cosine similarity
    index = faiss.IndexFlatIP(dim)
    return index


def ingest_files(input_dir: str, output_dir: str, model_name: str = "nomic-ai/nomic-embed-text-v1", max_tokens: int = 300, overlap_sentences: int = 2, urls_file: str = None):
    docs_meta = []
    vectors = []

    # local files: pdf, txt, md, pptx, docx, html
    patterns = ["**/*.pdf", "**/*.txt", "**/*.md", "**/*.pptx", "**/*.docx", "**/*.html", "**/*.htm"]
    files = []
    for p in patterns:
        files.extend(list(Path(input_dir).glob(p)))

    for file_path in tqdm(files, desc="Local files"):
        ext = file_path.suffix.lower()
        text = ""
        pages = []
        try:
            if ext == ".pdf":
                pages = extract_pages_from_pdf(str(file_path))
            elif ext in [".txt", ".md"]:
                with open(file_path, "r", encoding="utf-8") as fh:
                    text = fh.read()
                pages = [(1, text)]
            elif ext == ".pptx":
                ppt_text = extract_text_from_pptx(str(file_path))
                pages = [(1, ppt_text)]
            elif ext == ".docx":
                try:
                    doc_text = extract_text_from_docx(str(file_path))
                    pages = [(1, doc_text)]
                except Exception:
                    pages = []
            else:
                pages = []
        except Exception:
            pages = []

        # For each extracted page/text, chunk and collect metadata + vectors
        for page_number, page_text in pages:
            if not page_text:
                continue
            try:
                chunks = chunk_text_semantic(page_text, max_tokens=max_tokens, overlap_sentences=overlap_sentences)
            except Exception:
                continue
            for i, chunk in enumerate(chunks):
                meta = {"source": str(file_path), "page": page_number, "chunk_id": i}
                docs_meta.append({"text": chunk, **meta})
                vectors.append(chunk)
            
        if urls_file:
            try:
                with open(urls_file, "r", encoding="utf-8") as f:
                    urls = [l.strip() for l in f if l.strip()]
            except Exception:
                urls = []
            for url in tqdm(urls, desc="URLs"):
                text = fetch_and_extract(url)
                if not text:
                    continue
                chunks = chunk_text_semantic(text, max_tokens=max_tokens, overlap_sentences=overlap_sentences)
                for i, chunk in enumerate(chunks):
                    meta = {"source": url, "chunk_id": i}
                    docs_meta.append({"text": chunk, **meta})
                    vectors.append(chunk)

    if len(vectors) == 0:
        print("No text found in PDFs or URLs.")
        return

    # compute embeddings in batches (use generic embed_texts helper)
    def embed_texts(texts, model_name=model_name, batch_size=32, device=None):
        # Try SentenceTransformer first for convenience
        try:
            embed_model = SentenceTransformer(model_name, trust_remote_code=True)
            emb = embed_model.encode(texts)
            return emb.astype('float32')
        except Exception:
            pass

        # Fallback to HF AutoModel mean-pooling
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
            model_hf = AutoModel.from_pretrained(model_name).to(device)
        except Exception:
            # Some community models require running remote repo code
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

    batch_size = 32
    all_embeddings = []
    for i in tqdm(range(0, len(vectors), batch_size), desc="Embedding"):
        batch_texts = vectors[i : i + batch_size]
        emb = embed_texts(batch_texts, model_name=model_name, batch_size=batch_size)
        all_embeddings.append(emb)
    all_embeddings = np.vstack(all_embeddings).astype('float32')
    all_embeddings = normalize_embeddings(all_embeddings)

    dim = all_embeddings.shape[1]
    index = build_index(dim)
    index.add(all_embeddings)

    os.makedirs(output_dir, exist_ok=True)
    index_path = os.path.join(output_dir, "faiss.index")
    meta_path = os.path.join(output_dir, "meta.pkl")
    save_faiss_index(index, index_path)
    save_metadata(docs_meta, meta_path)
    print(f"Saved index to {index_path} and metadata to {meta_path}")


def append_file(file_path: str, model_name: str = "nomic-ai/nomic-embed-text-v1", max_tokens: int = 300, overlap_sentences: int = 2, index_path: str = "data/faiss.index", meta_path: str = "data/meta.pkl", force: bool = False) -> dict:
    """Extract, chunk, embed and append a single local file to the FAISS index and metadata.
    Returns {"indexed_chunks": int, "error": str|None}.
    """
    p = Path(file_path)
    ext = p.suffix.lower()
    text = ""
    try:
        if ext == ".pdf":
            pages = extract_pages_from_pdf(str(p))
            text = None
        elif ext in [".txt", ".md"]:
            with open(p, "r", encoding="utf-8") as fh:
                text = fh.read()
            pages = [(1, text)]
        elif ext == ".pptx":
            text = extract_text_from_pptx(str(p))
            pages = [(1, text)]
        elif ext == ".docx":
            try:
                text = extract_text_from_docx(str(p))
                pages = [(1, text)]
            except Exception:
                pages = []
        else:
            try:
                with open(p, "r", encoding="utf-8") as fh:
                    text = fh.read()
                pages = [(1, text)]
            except Exception:
                pages = []
    except Exception:
        return {"indexed_chunks": 0, "error": "extraction failed"}

    if not pages:
        return {"indexed_chunks": 0, "error": "no text extracted"}
    # If metadata exists and file already indexed, skip unless force=True
    try:
        if os.path.exists(meta_path) and not force:
            existing_meta = []
            try:
                from .embeddings_utils import load_metadata
                existing_meta = load_metadata(meta_path)
            except Exception:
                existing_meta = []
            for m in existing_meta:
                if m.get("source") == str(p):
                    return {"indexed_chunks": 0, "error": None, "skipped": True}
    except Exception:
        pass

    # Build per-page chunks and metas
    metas = []
    chunks_all = []
    if ext == ".pdf":
        for page_num, page_text in pages:
            if not page_text:
                continue
            page_chunks = chunk_text_semantic(page_text, max_tokens=max_tokens, overlap_sentences=overlap_sentences)
            for i, c in enumerate(page_chunks):
                metas.append({"source": str(p), "page": page_num, "chunk_id": i, "text": c})
                chunks_all.append(c)
    else:
        chunks = chunk_text_semantic(text, max_tokens=max_tokens, overlap_sentences=overlap_sentences)
        for i, c in enumerate(chunks):
            metas.append({"source": str(p), "page": 1, "chunk_id": i, "text": c})
            chunks_all.append(c)

    if not chunks_all:
        return {"indexed_chunks": 0, "error": "no chunks created"}

    # embeddings
    try:
        def embed_texts_local(texts, model_name=model_name, batch_size=32):
            try:
                m = SentenceTransformer(model_name)
                emb = m.encode(texts, convert_to_numpy=True, show_progress_bar=False)
                return emb.astype('float32')
            except Exception:
                pass
            device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
                model_hf = AutoModel.from_pretrained(model_name).to(device)
            except Exception:
                tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=True)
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

        batch_size = 32
        emb_batches = []
        for i in range(0, len(chunks_all), batch_size):
            batch = chunks_all[i : i + batch_size]
            emb = embed_texts_local(batch, model_name=model_name, batch_size=batch_size)
            emb_batches.append(emb)
        all_emb = np.vstack(emb_batches).astype('float32')
        all_emb = normalize_embeddings(all_emb)
    except Exception as e:
        return {"indexed_chunks": 0, "error": f"embedding error: {e}"}
    try:
        add_embeddings_to_index(index_path, all_emb)
        append_metadata(meta_path, metas)
    except Exception as e:
        return {"indexed_chunks": 0, "error": f"index append error: {e}"}

    return {"indexed_chunks": len(chunks_all), "error": None}


def upload_and_index_session(
    file_paths: list,
    model_name: str = "nomic-ai/nomic-embed-text-v1",
    max_tokens: int = 300,
    overlap_sentences: int = 2,
):
    """Create a timestamped session folder in `data/uploads/`, copy the provided
    local file paths into it (if not already inside), and index them using
    `append_file`. Returns a summary string similar to the UI's previous behavior.
    """
    upload_root = Path("data/uploads")
    upload_root.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_upload_dir = upload_root / ts
    session_upload_dir.mkdir(parents=True, exist_ok=True)

    session_index = session_upload_dir / "faiss.index"
    session_meta = session_upload_dir / "meta.pkl"

    total_indexed = 0
    details = []

    for src in file_paths:
        try:
            p = Path(src)
            dest = session_upload_dir / p.name
            if str(p.resolve()) != str(dest.resolve()):
                try:
                    shutil.copy(src, dest)
                except Exception:
                    # if copy fails, try to use source path directly
                    dest = p
            res = append_file(str(dest), model_name=model_name, max_tokens=max_tokens, overlap_sentences=overlap_sentences, index_path=str(session_index), meta_path=str(session_meta), force=True)
            if res.get("error"):
                details.append(f"{Path(dest).name}: ERROR: {res['error']}")
            elif res.get("skipped"):
                details.append(f"{Path(dest).name}: already indexed (skipped)")
            else:
                indexed = int(res.get("indexed_chunks", 0))
                total_indexed += indexed
                details.append(f"{Path(dest).name}: indexed {indexed} chunks")
        except Exception as e:
            details.append(f"{src}: ERROR: {e}")

    # get session index size
    try:
        idx = load_faiss_index(str(session_index))
        total = getattr(idx, "ntotal", None)
    except Exception:
        total = None

    summary = (
        f"Session upload folder: {session_upload_dir}.\nIndexed {total_indexed} chunks from {len(file_paths)} file(s). Session index size={total}\n"
        + "\n".join(details)
    )
    return summary

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True, help="Folder containing PDFs")
    parser.add_argument("--output-dir", required=True, help="Where to save FAISS index and metadata")
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--urls-file", default=None, help="Optional file with one URL per line to fetch and index")
    args = parser.parse_args()
    ingest_files(args.input_dir, args.output_dir, model_name=args.model, urls_file=args.urls_file)


if __name__ == "__main__":
    main()

