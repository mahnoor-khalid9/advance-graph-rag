import os
import time
import shutil
import logging
import gradio as gr
from pathlib import Path

# Imports from your optimized src modules
from src.serve_utils import answer
from src.embeddings import upload_and_index_session
# New Graph logic imports
from src.graph_index import HierarchicalGraphManager
from src.llm import generate_answer # Used for the summarization callback

# Constants
DEFAULT_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
EMBED_MODEL = "nomic-ai/nomic-embed-text-v1"
use_hf_api = True
def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

    with gr.Blocks(title="Graph-Vector RAG Architect", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
            <div style="text-align: center;">

            # 🏗️ ContextMap: A Hybrid Graph-Vector RAG Architect
            **Your Source-Grounded Research Partner.** *Inspired by NotebookLM, built for technical depth.*

            1. **Upload** your PDFs, PPTX, or Research Papers.
            2. **Index** to build a semantic Graph-Vector hierarchy.
            3. **Consult** with your documents to find hidden connections with page-level citations.

            </div>
        """)
        
        
        # --- Sidebar / Settings ---
        with gr.Accordion("⚙️ Pipeline & Model Settings", open=False):
            with gr.Row():
                backend = gr.Dropdown(choices=["huggingface", "ollama"], value="hf", label="LLM Backend")
                llm_model = gr.Textbox(value=DEFAULT_MODEL, label="Generation Model")
                emb_model = gr.Textbox(value=EMBED_MODEL, label="Embedding Model")

        with gr.Row():
            # --- Left: Chat Area ---
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(label="Architect Chat", height=600, show_copy_button=True)
                
                def chat_wrapper(message, history, backend_val, model_val):
                    """
                    Calls the hybrid-optimized answer function.
                    The 'answer' function now internally handles Hybrid Retrieval.
                    """
                    try:
                        full_response, sources = answer(message, use_hf_api, backend_val, model_val)
                        
                        # Formatting output for better UI readability
                        formatted_res = f"{full_response}\n\n---\n**Sources:**\n{sources}"
                        return formatted_res
                    except Exception as e:
                        logging.error(f"Chat Error: {e}")
                        return f"⚠️ An error occurred: {str(e)}"

                gr.ChatInterface(
                    fn=chat_wrapper,
                    chatbot=chatbot,
                    additional_inputs=[backend, llm_model],
                    examples=[["Summarize the main themes of these documents."], ["What are the core entities mentioned?"]],
                )

            # --- Right: Ingestion Area ---
            with gr.Column(scale=1, variant="panel"):
                gr.Markdown("### 📥 Data Ingestion")
                
                uploader = gr.File(
                    label="Upload Documents",
                    file_count="multiple",
                    file_types=[".pdf", ".txt", ".pptx", ".docx", ".md"]
                )
                
                paste_text = gr.Textbox(label="Paste Content", lines=5, placeholder="Enter text manually...")
                
                with gr.Row():
                    max_tokens = gr.Slider(100, 1000, value=400, step=50, label="Chunk Size")
                    overlap = gr.Slider(0, 5, value=2, step=1, label="Overlap (Sentences)")

                upload_btn = gr.Button("🚀 Process & Index", variant="primary")
                status_msg = gr.Markdown("*System ready.*")

        # --- Ingestion Handler ---
        def handle_upload(files, text, emb_model_val, llm_backend, llm_model_val, tokens, over):
            if not files and not text:
                return "⚠️ Please provide files or text."
            
            yield "⏳ Phase 1/3: Extracting text & Vector Indexing..."
            
            staging = Path("data/_staging")
            staging.mkdir(parents=True, exist_ok=True)
            saved_paths = []

            if text:
                p_path = staging / f"pasted_{int(time.time())}.txt"
                p_path.write_text(text, encoding="utf-8")
                saved_paths.append(str(p_path))

            for f in files or []:
                dest = staging / Path(f.name).name
                shutil.copy(f.name, dest)
                saved_paths.append(str(dest))

            try:
                # 1. Standard Vector Indexing
                session_folder_str, total_chunks = upload_and_index_session(
                    saved_paths, 
                    model_name=emb_model_val, 
                    max_tokens=tokens, 
                    overlap_sentences=over
                )
                
                session_path = Path(session_folder_str)

                yield f"📦 Phase 1 Complete: Created {total_chunks} semantic chunks."

                # 2. Graph Initialization
                gm = HierarchicalGraphManager(storage_path=session_path / "graph_data.pkl")
                
                # 3. Self-Build Logic
                yield "⏳ Phase 2/3: Analyzing Semantic Clusters..."
                gm.build_from_vectors(
                    idx_path=session_path / "faiss.index", 
                    meta_path=session_path / "meta.pkl", 
                    threshold=0.82
                )
                
                # 4. Hierarchy & Summaries
                yield "⏳ Phase 3/3: Generating Global Summaries..."
                def summarizer(prompt):
                    return generate_answer(prompt, [""], backend=llm_backend, model_name=llm_model_val, use_hf_api=use_hf_api)
                gm.build_hierarchy(llm_summarizer_callback=summarizer)

                yield  "⏳Finalizing and saving graph..."
                gm.save() # Persists everything to graph_data.pkl
                

                yield f"✅ Success! Session {session_path.name} is fully indexed (Vector + Graph).\nCreated {total_chunks} semantic chunks."
                
            except Exception as e:
                logging.exception("Ingestion failed")
                yield f"❌ Error: {str(e)}"

        # Link button to handler with ALL necessary inputs
        upload_btn.click(
            fn=handle_upload,
            inputs=[uploader, paste_text, emb_model, backend, llm_model, max_tokens, overlap],
            outputs=[status_msg]
        )

    demo.queue(default_concurrency_limit=1).launch(
        show_api=False, 
        max_file_size="50mb",
        share=False # Set to True if you want a public link
    )

if __name__ == "__main__":
    main()