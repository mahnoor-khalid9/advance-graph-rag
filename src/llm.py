import subprocess
import re
import html
import os
from typing import List
import logging

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.utils import logging as tf_logging

# Optional HF Inference API client
try:
    from huggingface_hub import InferenceApi
    _HF_INFERENCE_AVAILABLE = True
except Exception:
    _HF_INFERENCE_AVAILABLE = False

# Optional: enable 8-bit loading when bitsandbytes is installed
try:
    import bitsandbytes as bnb  # optional: enable 8-bit loads if available
    _BNB_AVAILABLE = True
except Exception:
    _BNB_AVAILABLE = False


def build_prompt(contexts: List[str], question: str) -> str:
    def clean_text(t: str) -> str:
        t = re.sub(r"-\s*\n\s*", "", t)
        t = t.replace("\r", " ").replace("\n", " ")
        t = html.unescape(t)
        t = re.sub(r"\s+", " ", t)
        return t.strip()

    seen = set()
    cleaned = []
    for c in contexts:
        if isinstance(c, str):
            s = clean_text(c)
            if s and s not in seen:
                seen.add(s)
                cleaned.append(s)

    ctx = "\n\n---\n\n".join(cleaned[:6])

    return f"""You are a scientific research assistant.

        Answer the question using ONLY the provided context.
        If the answer is not explicitly present, say "I don't know".

        Context:
        {ctx}

        Question:
        {question}

        Answer:
    """


class HFGenerator:
    def __init__(self, model_name: str = "mistralai/Mistral-7B-Instruct-v0.2"):
        self.use_cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.use_cuda else "cpu")

        tf_logging.set_verbosity_info()
        logging.getLogger("transformers").setLevel(logging.INFO)

        print(f"[LLM] torch.__version__={torch.__version__}")
        print(f"[LLM] CUDA available: {self.use_cuda}")

        if self.use_cuda:
            try:
                print(f"[LLM] CUDA device count: {torch.cuda.device_count()}")
                for i in range(torch.cuda.device_count()):
                    print(f"[LLM] device {i}: {torch.cuda.get_device_name(i)}")
            except Exception:
                pass

        # Hugging Face token
        hf_token = (
            os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACE_HUB_TOKEN")
            or os.environ.get("hf_token")
        )

        # -----------------------------
        # Quantization: CUDA ONLY
        # -----------------------------
        bnb_config = None
        if self.use_cuda:
            try:
                from transformers import BitsAndBytesConfig

                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                )
                print("[LLM] 4-bit bitsandbytes quantization ENABLED")
            except Exception as e:
                print(f"[LLM] bitsandbytes unavailable, disabling quantization: {e}")
                bnb_config = None
        else:
            print("[LLM] Running on CPU, quantization DISABLED")

        # -----------------------------
        # Load tokenizer
        # -----------------------------
        print(f"[LLM] Loading tokenizer for {model_name} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            use_auth_token=hf_token if hf_token else None,
        )

        # -----------------------------
        # Load model
        # -----------------------------
        model_kwargs = {
            "use_auth_token": hf_token if hf_token else None,
            "torch_dtype": torch.float16 if self.use_cuda else torch.float32,
            "use_cache": True,
        }

        if self.use_cuda:
            model_kwargs["device_map"] = "auto"
            model_kwargs["attn_implementation"] = "sdpa"

        if bnb_config is not None:
            model_kwargs["quantization_config"] = bnb_config

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **model_kwargs,
        )

        # Report device placement
        if hasattr(self.model, "hf_device_map"):
            print(f"[LLM] hf_device_map: {self.model.hf_device_map}")
        else:
            try:
                print(f"[LLM] model device: {next(self.model.parameters()).device}")
            except Exception:
                pass

        if not self.use_cuda:
            self.model = self.model.to(self.device)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.max_pos = getattr(self.model.config, "max_position_embeddings", 2048)


    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        deterministic: bool = True,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_pos - max_new_tokens,
            padding=False,
        )

        # Move inputs to the model's device (handles sharded models)
        try:
            model_device = next(self.model.parameters()).device
            inputs = {k: v.to(model_device) for k, v in inputs.items()}
        except Exception:
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=not deterministic,
            temperature=None if deterministic else temperature,
            top_p=None if deterministic else top_p,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        # Mixed precision only on CUDA
        if self.use_cuda:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = self.model.generate(**inputs, **gen_kwargs)
        else:
            outputs = self.model.generate(**inputs, **gen_kwargs)

        # Decode
        decoded = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True,
        )

        # Return only the generated continuation
        return decoded[len(prompt):].strip()



def generate_with_ollama(model_name: str, prompt: str) -> str:
    try:
        proc = subprocess.run(
            ["ollama", "run", model_name],
            input=prompt,
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()
    except Exception as e:
        return f"Ollama error: {e}"


def generate_with_hf_api(model_name: str, prompt: str, max_new_tokens: int = 1024) -> str:
    """Use Hugging Face Inference API for generation (fallback for Spaces deployments).

    Requires `HF_TOKEN` in the environment and `huggingface-hub` installed.
    """
    if not _HF_INFERENCE_AVAILABLE:
        return "HF Inference client not available. Install huggingface-hub."

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if not hf_token:
        return "HF_TOKEN/HUGGINGFACE_HUB_TOKEN is not set in environment (required for HF Inference API)."

    try:
        client = InferenceApi(repo_id=model_name, token=os.environ.get("HF_TOKEN"))
        # pass basic generation parameters; Inference API may vary per model
        out = client(inputs=prompt, parameters={"max_new_tokens": max_new_tokens, "temperature": 0.0})

        # response formats differ; try to extract text
        if isinstance(out, dict):
            # sometimes returns {'generated_text': '...'}
            if "generated_text" in out:
                return out["generated_text"]
            # sometimes returns {'error': '...'}
            if "error" in out:
                return f"HF API error: {out['error']}"
            return str(out)
        if isinstance(out, list):
            # sometimes returns a list of dicts
            first = out[0]
            if isinstance(first, dict) and "generated_text" in first:
                return first["generated_text"]
            if isinstance(first, str):
                return first
            return str(out)
        if isinstance(out, str):
            return out
        return str(out)
    except Exception as e:
        return f"HF Inference API error: {e}"



def generate_answer(
    question: str,
    contexts: List[str],
    backend: str = "hf",
    model_name: str = "",
    use_hf_api: bool = False,
    max_new_tokens: int = 1024,
) -> str:

    prompt = build_prompt(contexts, question)

    # If configured to use HF Inference API (e.g., Spaces deployment), prefer it
    if use_hf_api:
        return generate_with_hf_api(model_name, prompt, max_new_tokens=max_new_tokens)

    if backend == "ollama":
        response =  generate_with_ollama(model_name, prompt)
    elif backend == "hf":
        generator = HFGenerator(model_name=model_name)
        response = generator.generate(
                prompt,
                max_new_tokens=max_new_tokens,
                deterministic=True,  # IMPORTANT for RAG
            ) 
    else:
        response = f"Unsupported backend: {backend}"

    return response

