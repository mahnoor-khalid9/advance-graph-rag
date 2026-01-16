import logging
import time
from pathlib import Path
from typing import List

from .context_retriever import retrieve_contexts
from .llm import generate_answer


DEFAULT_INDEX = "data/faiss.index"
DEFAULT_META = "data/meta.pkl"


def answer(query: str, backend: str = "hf", model_name: str = "mistralai/Mistral-7B-Instruct-v0.2"):
    """Serve helper: retrieve contexts, call generator, and format sources."""
    use_hf_api = True 
    # if backend == "hf" else False
    t_start_total = time.time()

    t0 = time.time()
    results = retrieve_contexts(DEFAULT_INDEX, DEFAULT_META, query, k=5, return_with_sources=True)
    retrieval_s = time.time() - t0

    if not results:
        logging.info("No indexed documents found for query: %s", query)
        return "No documents indexed. Run the ingest script first.", "[]"

    contexts = [r["text"] for r in results]

    t1 = time.time()
    try:
        ans = generate_answer(query, contexts, backend=backend, model_name=model_name, use_hf_api=use_hf_api)
    except Exception as e:
        logging.exception("Generation failed for query=%s: %s", query, e)
        raise
    generation_s = time.time() - t1

    pages_by_file = {}
    order = []
    for r in results:
        src = r.get("source") or "unknown"
        page = r.get("page")
        try:
            name = Path(str(src)).name
        except Exception:
            name = str(src)
        if name not in pages_by_file:
            pages_by_file[name] = set()
            order.append(name)
        if isinstance(page, int):
            pages_by_file[name].add(page)

    sources_lines = []
    for name in order:
        pages = sorted(list(pages_by_file[name]))
        if pages:
            pages_str = ",".join(str(p) for p in pages)
            sources_lines.append(f"- {name} (pages: {pages_str})")
        else:
            sources_lines.append(f"- {name}")

    sources = "\n".join(sources_lines)

    total_s = time.time() - t_start_total

    try:
        src_parts = []
        for name in order:
            pages = sorted(list(pages_by_file[name]))
            if pages:
                src_parts.append(f"{name}:pages={','.join(str(p) for p in pages)}")
            else:
                src_parts.append(name)
        sources_compact = "; ".join(src_parts) if src_parts else "[]"

        logging.info(
            "Answer returned | query=%s | backend=%s | model=%s | sources=%s | answer_len=%d | retrieval_s=%.3f | generation_s=%.3f | total_s=%.3f",
            query,
            backend,
            model_name,
            sources_compact,
            len(ans) if isinstance(ans, str) else 0,
            retrieval_s,
            generation_s,
            total_s,
        )
    except Exception as e:
        logging.warning("Failed to log answer event: %s", e)

    return ans, sources
