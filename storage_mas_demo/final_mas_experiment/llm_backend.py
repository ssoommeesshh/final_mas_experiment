import json
import os
from typing import Any, Dict


class LocalHFBackend:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.pipeline = None
        self._load_model()

    def _load_model(self):
        try:
            from transformers import pipeline
            import torch
            self.pipeline = pipeline(
                "text-generation",
                model=self.model_name,
                device_map="auto",
                torch_dtype=torch.float16,
                trust_remote_code=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load local Hugging Face model '{self.model_name}'. "
                f"Install transformers/torch and use a T4-compatible model. Error: {exc}"
            ) from exc

    def generate(self, prompt: str) -> str:
        if self.pipeline is None:
            raise RuntimeError("Local HF backend is not initialized.")

        output = self.pipeline(
            prompt,
            max_new_tokens=192,
            temperature=0.7,
            do_sample=True,
            top_p=0.95,
            pad_token_id=self.pipeline.tokenizer.eos_token_id,
            return_full_text=True,
        )
        text = output[0]["generated_text"]
        return text[len(prompt):].strip()


class BackendFactory:
    @staticmethod
    def make(model_name: str):
        return LocalHFBackend(model_name=model_name)
