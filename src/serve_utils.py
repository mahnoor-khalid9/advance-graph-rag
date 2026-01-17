import logging
import time
import json
from pathlib import Path
from typing import List, Tuple, Dict, Set
from collections import defaultdict
from itertools import groupby
from operator import itemgetter
from .context_retriever import retrieve_hybrid_context
from .llm import generate_answer


# Configuration Constants
DEFAULT_INDEX = "data/uploads/faiss.index"
DEFAULT_META = "data/uploads/meta.pkl"


def format_sources(results: List[dict]) -> str:
    """
    Optimized for memory, speed, and readability. 
    Groups pages into ranges (e.g., 1-3, 5) for cleaner UI.
    """
    if not results:
        return "No specific sources identified."

    # 1. Use defaultdict to skip 'if key in dict' checks
    source_map = defaultdict(set)
    
    # 2. Optimized Loop
    for r in results:
        # Avoid repeated Path object creation inside loop
        raw_src = r.get("source", "unknown")
        filename = raw_src.split('/')[-1] if '/' in str(raw_src) else raw_src.split('\\')[-1]
        
        page = r.get("page")
        if page is not None:
            try:
                source_map[filename].add(int(page))
            except (ValueError, TypeError):
                continue

    # 3. Format with Page Range Compression
    source_lines = []
    for name in sorted(source_map.keys()):
        pages = sorted(list(source_map[name]))
        
        if not pages:
            source_lines.append(f"- **{name}**")
            continue

        # Logic to turn [1, 2, 3, 5] into "1-3, 5"
        ranges = []
        for _, g in groupby(enumerate(pages), lambda x: x[0] - x[1]):
            group = list(map(itemgetter(1), g))
            if len(group) > 1:
                ranges.append(f"{group[0]}-{group[-1]}")
            else:
                ranges.append(str(group[0]))
        
        source_lines.append(f"- **{name}** (Pages: {', '.join(ranges)})")
            
    return "\n".join(source_lines)



def answer(query: str, use_hf_api: bool = True,backend: str = "hf", model_name: str = "mistralai/Mistral-7B-Instruct-v0.2") -> Tuple[str, str]:
    """
    Enhanced backend helper using Hybrid (Vector + Hierarchical Graph) RAG.
    """
    t_start = time.perf_counter()

    # 1. HYBRID RETRIEVAL PHASE
    try:
        hybrid_data_str = retrieve_hybrid_context(query, k=5)
        logging.info(f"DEBUG: Initial load type: {type(hybrid_data_str)}")
        hybrid_data = json.loads(hybrid_data_str)
        if isinstance(hybrid_data, str):
            logging.info("⚠️ Double-encoding detected. Loading context again...")
            hybrid_data = json.loads(hybrid_data)
        vector_results = hybrid_data.get("vector_context", [])
        graph_themes = hybrid_data.get("graph_context", [])

        logging.info(f"✅ Successfully loaded {len(vector_results)} vector chunks.")
        
    except Exception as e:
        logging.error(f"Hybrid Retrieval error: {e}")
        return "I encountered an error accessing the document and graph database.", ""

    if not vector_results or not graph_themes:
        return "No relevant documents or thematic summaries found.", ""

    # 2. CONTEXT PREPARATION
    # Merge local snippets and high-level community summaries
    local_context = "\n".join(v["text"] for v in vector_results)
    
    # Format the hierarchical context separately to guide the LLM
    hierarchical_context = ""
    if graph_themes:
        hierarchical_context = "\n--- GLOBAL THEMES & COMMUNITY SUMMARIES ---\n"
        hierarchical_context += "\n".join([f"- {summary}" for summary in graph_themes])

    # Final context sent to LLM
    final_contexts = [f"{local_context}\n{hierarchical_context}"]
    
    # Generate sources from vector results
    sources_markdown = format_sources(vector_results)
    
    t_retrieval = time.perf_counter() - t_start

    # 3. GENERATION PHASE
    try:
        ans = generate_answer(
            query, 
            final_contexts, 
            backend=backend, 
            model_name=model_name, 
            use_hf_api=use_hf_api
        )
    except Exception as e:
        logging.exception(f"LLM Generation failed: {e}")
        return "The AI model failed to generate a response. Please try again later.", ""

    t_total = time.perf_counter() - t_start
    
    # 4. ENHANCED LOGGING
    logging.info(
        f"HYBRID_RAG_EVENT | query='{query[:50]}...' | "
        f"retrieval={t_retrieval:.3f}s | total={t_total:.3f}s | "
        f"chunks={len(vector_results)} | communities={len(graph_themes)}"
    )

    return ans, sources_markdown