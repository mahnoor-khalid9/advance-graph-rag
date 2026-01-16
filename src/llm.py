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
        # Primary device for small models. For large models, we rely on device_map="auto".
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Make transformers more verbose so we can see checkpoint/shard activity
        tf_logging.set_verbosity_info()
        logging.getLogger("transformers").setLevel(logging.INFO)

        print(f"[LLM] torch.__version__={torch.__version__}")
        print(f"[LLM] CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            try:
                print(f"[LLM] CUDA device count: {torch.cuda.device_count()}")
                for i in range(torch.cuda.device_count()):
                    try:
                        print(f"[LLM] device {i}: {torch.cuda.get_device_name(i)}")
                    except Exception:
                        pass
            except Exception as e:
                print(f"[LLM] CUDA device details error: {e}")
            try:
                smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True)
                print("[LLM] nvidia-smi:\n" + smi.stdout.strip())
            except Exception:
                pass

        # Accept several common env var names (some users set lowercase)
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or os.environ.get("hf_token")
        bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                )

        # Pass the token using the transformers expected kwarg `use_auth_token` when provided.
        try:
            print(f"[LLM] Loading tokenizer for {model_name} ...")
            if hf_token:
                #Use QLoRA with 4-bit precision to reduce ram usage. Is more efficient because we don't have to load the full model this way
                self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, use_auth_token=hf_token)
                self.model = AutoModelForCausalLM.from_pretrained(model_name, 
                                                                  use_auth_token=hf_token, 
                                                                  device_map="auto",
                                                                  torch_dtype=torch.float16,
                                                                  quantization_config=bnb_config,
                                                                  attn_implementation="sdpa",  # fast attention
                                                                  use_cache=True,)
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
                self.model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_config)

            print(f"[LLM] Model loaded. Inspecting device map...")
            # report where params live
            if hasattr(self.model, "hf_device_map"):
                print(f"[LLM] hf_device_map: {self.model.hf_device_map}")
            elif hasattr(self.model, "device_map"):
                print(f"[LLM] device_map: {self.model.device_map}")
            else:
                try:
                    dev = next(self.model.parameters()).device
                    print(f"[LLM] model parameters device: {dev}")
                except Exception:
                    pass

            # Don't force .to(self.device) for device_map sharded models
            if not (hasattr(self.model, "hf_device_map") or hasattr(self.model, "device_map")):
                self.model = self.model.to(self.device)

        except OSError as e:
            hint = (
                "Could not load Hugging Face model '{m}'.\n"
                "If this is a private repo, set HF_TOKEN or HUGGINGFACE_HUB_TOKEN in your environment.\n"
                "Example (PowerShell): $env:HF_TOKEN=\"hf_xxx\"\n"
                "Or pass a public model identifier available on https://huggingface.co/models.\n"
            ).format(m=model_name)
            print(f"[LLM] Model load failed: {e}")
            raise RuntimeError(hint + str(e)) from e

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.max_pos = getattr(self.model.config, "max_position_embeddings", 2048)

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 1024,
        deterministic: bool = True,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_pos - max_new_tokens,
        )
        # move inputs to the same device as model parameters (handles sharded models)
        try:
            model_device = next(self.model.parameters()).device
            inputs = {k: v.to(model_device) for k, v in inputs.items()}
        except Exception:
            inputs = inputs.to(self.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=not deterministic,
            temperature=None if deterministic else temperature,
            top_p=None if deterministic else top_p,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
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

