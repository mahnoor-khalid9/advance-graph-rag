import os
import shutil
from datetime import datetime
import gradio as gr
from typing import List
from pathlib import Path
import numpy as np
import subprocess
import torch
import logging
import time
from sentence_transformers import SentenceTransformer

from src.context_retriever import retrieve_contexts
from src.llm import generate_answer
from src.serve_utils import answer
from src.embeddings_utils import load_faiss_index
from src.embeddings import append_file, upload_and_index_session


DEFAULT_INDEX = "data/faiss.index"
DEFAULT_META = "data/meta.pkl"


def main():
    import os
    import time
    import shutil
    import logging
    import subprocess
    from pathlib import Path

    import torch
    import gradio as gr

    # -----------------------------
    # Logging & CUDA diagnostics
    # -----------------------------
    logging.basicConfig(
        level=logging.INFO,
        format='[Serve] %(asctime)s %(levelname)s %(message)s'
    )
    logging.getLogger('transformers').setLevel(logging.WARNING)

    logging.info(f"torch.__version__={torch.__version__}")
    logging.info(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        try:
            print(f"[Serve] CUDA device count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                try:
                    print(f"[Serve] device {i}: {torch.cuda.get_device_name(i)}")
                except Exception:
                    pass

            smi = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.free,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
            )
            print("[Serve] nvidia-smi:\n" + smi.stdout.strip())
        except Exception as e:
            print(f"[Serve] GPU info error: {e}")

    # -----------------------------
    # Gradio UI
    # -----------------------------
    with gr.Blocks() as demo:

        # =====================================================
        # TOP: TWO-COLUMN LAYOUT (CHAT + INGESTION)
        # =====================================================
        with gr.Row():
            # -------- LEFT COLUMN (CHAT / CONTROLS)
            with gr.Column(scale=3, min_width=600, variant="panel"):
                gr.Markdown("# Advanced RAG Architect")
                gr.Markdown(
                    "Powered by FAISS, SentenceTransformers and Hugging Face Inference API"
                )

                with gr.Row():
                    backend = gr.Dropdown(
                        choices=["hf", "ollama"],
                        value="hf",
                        label="Backend",
                    )
                    model_name = gr.Textbox(
                        value="mistralai/Mistral-7B-Instruct-v0.2",
                        label="Generation model",
                    )

                embed_model = gr.Textbox(
                    value="nomic-ai/nomic-embed-text-v1",
                    label="Embedding model",
                )

                default_use_hf_api = (
                    os.environ.get("DEPLOYMENT_MODE", "local").lower() == "space"
                    or os.environ.get("USE_HF_INFERENCE") == "1"
                )

                out_answer = gr.Textbox(label="Answer", lines=15)
                out_sources = gr.Textbox(label="Source files (with pages)", lines=3)

            # -------- RIGHT COLUMN (INGESTION)
            with gr.Column(scale=1, min_width=300, variant="panel"):
                gr.Markdown("### Ingestion Pipeline")

                gr.Markdown("**Option A: Upload files**")
                uploader = gr.File(
                    label="Upload files (PDF / TXT / PPTX / DOCX)",
                    file_count="multiple",
                )

                gr.Markdown("**Option B: Paste text**")
                paste_text = gr.Textbox(
                    label="Paste article or notes here...",
                    lines=8,
                )

                upload_btn = gr.Button("Ingest Data")
                upload_status = gr.Textbox(label="Upload status", lines=4)

        # =====================================================
        # BOTTOM: FULL-WIDTH QUERY BAR
        # =====================================================
        gr.Markdown("---")

        with gr.Row():
            query_in = gr.Textbox(
                placeholder="Ask a question about your documents…",
                lines=1,
                scale=10,
                show_label=False,
            )
            ask_btn = gr.Button(
                "Ask",
                scale=1
            )

        # -----------------------------
        # Upload handler
        # -----------------------------
        def handle_upload(
            files,
            paste_text_val,
            model_name: str = "nomic-ai/nomic-embed-text-v1",
            max_tokens: int = 300,
            overlap_sentences: int = 2,
        ):
            if not files and not paste_text_val:
                return "No files or text provided."

            staging = Path("data/_staging_uploads")
            staging.mkdir(parents=True, exist_ok=True)

            saved_paths = []

            if paste_text_val:
                fname = f"pasted_{int(time.time())}.txt"
                dest = staging / fname
                try:
                    dest.write_text(paste_text_val, encoding="utf-8")
                    saved_paths.append(str(dest))
                except Exception:
                    pass

            for f in files or []:
                src = getattr(f, "name", None) or f
                dest = staging / Path(src).name
                try:
                    if str(src) != str(dest):
                        shutil.copy(src, dest)
                    saved_paths.append(str(dest))
                except Exception:
                    try:
                        saved_paths.append(str(src))
                    except Exception:
                        pass

            summary = upload_and_index_session(
                saved_paths,
                model_name=model_name,
                max_tokens=max_tokens,
                overlap_sentences=overlap_sentences,
            )
            return summary

        # -----------------------------
        # Wire up events
        # -----------------------------
        upload_btn.click(
            fn=handle_upload,
            inputs=[uploader, paste_text, embed_model],
            outputs=[upload_status],
        )

        ask_btn.click(
            fn=answer,
            inputs=[query_in, backend, model_name],
            outputs=[out_answer, out_sources],
        )

        query_in.submit(
            fn=answer,
            inputs=[query_in, backend, model_name],
            outputs=[out_answer, out_sources],
        )

    demo.launch(server_name="0.0.0.0", server_port=7860)

if __name__ == "__main__":
    main()
