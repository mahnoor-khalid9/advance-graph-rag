import networkx as nx
import community as community_louvain
import pickle
from typing import List, Dict, Any
from pathlib import Path
import logging
import numpy as np
import faiss 
from .embeddings_utils import load_metadata
class HierarchicalGraphManager:
    def __init__(self, storage_path: str = "data/uploads/graph_data.pkl"):
        self.storage_path = Path(storage_path)
        self.G = nx.Graph()
        self.community_reports = {}  # {comm_id: "Summary text"}
        self.node_to_community = {}  # {node: comm_id}
        self.load()

    def build_from_vectors(self, idx_path, meta_path, threshold=0.85):
        """
        Builds a semantic proximity graph by extracting vectors from FAISS.
        No LLM is used for the graph construction phase.
        """
        logging.info(f"🕸️ Building Semantic Graph from: {meta_path}, {idx_path.name}")
        
        try:
            # 1. Load FAISS index
            index = faiss.read_index(str(idx_path))
            n_total = index.ntotal
            
            if n_total == 0:
                logging.warning("⚠️ FAISS index is empty. Cannot build graph.")
                return

            # 2. Extract Vectors (Safe Fallback)
            try:
                # Attempt direct reconstruction
                embeddings = np.zeros((n_total, index.d), dtype='float32')
                for i in range(n_total):
                    embeddings[i] = index.reconstruct(i)
            except Exception:
                logging.warning("⚠️ Index does not support reconstruction. Graph build aborted.")
                return
            
            # 3. Load Metadata (Chunks)
            metadata = load_metadata(meta_path)
 
            if n_total != len(metadata):
                logging.warning(f"⚠️ Data Mismatch: FAISS index has {n_total} items, "
                                f"but Metadata has {len(metadata)}. Processing first {n_total}.")
                metadata = metadata[:n_total]

            # 4. Semantic Similarity Matrix
            # Using CPU-efficient dot product on normalized vectors
            faiss.normalize_L2(embeddings)
            sim_matrix = np.dot(embeddings, embeddings.T)
            logging.info(f"Computed similarity matrix of shape {sim_matrix.shape}")

            # 5. Build Relationships based on Semantic Threshold
            triples = []
            for i in range(n_total):
                for j in range(i + 1, n_total):
                    score = sim_matrix[i][j]
                    if score > threshold:
                        triples.append({
                            "h": metadata[i]['text'], 
                            "t": metadata[j]['text'],
                            "r": f"similarity_{score:.2f}"
                        })
            
            self.add_relationships(triples)
            logging.info(f"✅ Semantic Graph built: {self.G.number_of_nodes()} nodes.")
            
        except Exception as e:
            logging.error(f"❌ Failed to build semantic graph: {e}")

    def add_relationships(self, triples: List[Dict[str, str]]):
        for t in triples:
            # Using text as nodes (NetworkX handles strings as hashable keys)
            self.G.add_edge(t['h'], t['t'], relation=t.get('r', 'related_to'))

    def build_hierarchy(self, llm_summarizer_callback):
        """Uses the LLM only for the final step: Summarizing identified clusters."""
        if len(self.G.nodes) < 2:
            logging.warning("⚠️ Graph too small for community detection.")
            return
            
        # 1. Community Detection (Louvain) - Purely Structural
        self.node_to_community = community_louvain.best_partition(self.G)
        
        communities = {}
        for node, comm_id in self.node_to_community.items():
            communities.setdefault(comm_id, []).append(node)
        
        # 2. Summarize (LLM used only here to describe the 'meaning' of the group)
        for comm_id, nodes in communities.items():
            # Truncate nodes list to avoid context overflow
            context = " | ".join([str(n)[:200] for n in nodes[:5]])
            prompt = f"Summarize the core theme connecting these related text chunks: {context}"
            self.community_reports[comm_id] = llm_summarizer_callback(prompt)
        
        self.save()

    def get_relevant_community_summaries(self, query: str) -> List[str]:
        query_words = set(query.lower().split())
        relevant_comm_ids = set()
        
        for node in self.G.nodes:
            # Check if any query word appears in the chunk text
            node_text = str(node).lower()
            if any(word in node_text for word in query_words):
                cid = self.node_to_community.get(node)
                if cid is not None:
                    relevant_comm_ids.add(cid)
                    
        return [self.community_reports[cid] for cid in relevant_comm_ids if cid in self.community_reports]

    def save(self):
        try:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.storage_path, 'wb') as f:
                pickle.dump({
                    'G': self.G, 
                    'reports': self.community_reports, 
                    'map': self.node_to_community
                }, f)
            logging.info(f"💾 Graph Saved: {self.G.number_of_nodes()} nodes.")
        except Exception as e:
            logging.error(f"❌ Save failed: {e}")

    def load(self):
        if self.storage_path.exists():
            try:
                with open(self.storage_path, 'rb') as f:
                    data = pickle.load(f)
                self.G = data.get('G', nx.Graph())
                self.community_reports = data.get('reports', {})
                self.node_to_community = data.get('map', {})
                logging.info(f"✅ Graph Loaded: {len(self.G.nodes)} nodes.")
            except Exception as e:
                logging.error(f"❌ Load failed: {e}")

                