import subprocess
import re
import html
import os
import logging
import torch
from typing import List
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.utils import logging as tf_logging
from huggingface_hub import InferenceClient
tf_logging.set_verbosity_error()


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
    def __init__(self, model_name: str = "mistralai/Mistral-7B-Instruct-v0.2", use_api: bool = False):
        self.use_api = use_api
        self.model_name = model_name
        self.use_cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.use_cuda else "cpu")
        
        # 1. Token Retrieval
        self.hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")

        if self.use_api:
            print(f"[LLM] Mode: API Inference ({model_name})")
            self.client = InferenceClient(model=model_name, token=self.hf_token)
        else:
            print(f"[LLM] Mode: Local Load | Device: {self.device}")

            # 2. 4-Bit Quantization (Now enabled for CPU in 2026)
            # Requires: bitsandbytes >= 0.45.0
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                # bfloat16 is much faster on modern CPUs (AVX-512)
                bnb_4bit_compute_dtype=torch.bfloat16 if not self.use_cuda else torch.float16,
                bnb_4bit_use_double_quant=True,
            )

            # 3. Tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, token=self.hf_token)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            # 4. Model Loading Logic
            model_kwargs = {
                "token": self.hf_token,
                "quantization_config": bnb_config,
                "trust_remote_code": True,
                # CRITICAL: device_map must be set to handle quantized layers on CPU
                "device_map": "auto" if self.use_cuda else "cpu", 
            }

            print(f"[LLM] Loading {model_name} in 4-bit on {self.device}...")
            self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

            self.max_pos = getattr(self.model.config, "max_position_embeddings", 2048)

    @torch.no_grad()
    def generate(self, prompt: str, deterministic: bool = False, max_new_tokens: int = 512, temperature: float = 0.7) -> str:
        if self.use_api:
            return self.client.text_generation(
                prompt, max_new_tokens=max_new_tokens, temperature=temperature, stop_sequences=["</s>"]
            )
        
        # Local Inference Path
        inputs = self.tokenizer(
            prompt, 
            return_tensors="pt", 
            truncation=True, 
            max_length=self.max_pos - max_new_tokens
        ).to(self.device)

        # Use CPU autocast (bfloat16) for a 2x speedup on compatible processors
        autocast_dtype = torch.float16 if self.use_cuda else torch.bfloat16
        device_type = "cuda" if self.use_cuda else "cpu"

        with torch.autocast(device_type=device_type, dtype=autocast_dtype):
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=not deterministic,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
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
    """Modern implementation using InferenceClient."""
    
    # 1. Check for Token
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if not hf_token:
        return "HF_TOKEN/HUGGINGFACE_HUB_TOKEN is not set in environment."

    # 2. Initialize the modern Client
    # This replaces the old InferenceApi
    client = InferenceClient(model=model_name, token=hf_token)

    try:
        # 3. Generate text
        # Parameters are now passed as direct keyword arguments, not a dict
        response = client.text_generation(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
            stop_sequences=["</s>"]
        )
        
        # InferenceClient returns the string directly by default
        return response.strip()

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

