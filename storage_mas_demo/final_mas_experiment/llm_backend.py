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
                dtype=torch.float16,
                trust_remote_code=True,
            )
            if hasattr(self.pipeline, "model") and hasattr(self.pipeline.model, "generation_config"):
                self.pipeline.model.generation_config.max_length = None
                self.pipeline.model.generation_config.max_new_tokens = 192
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load local Hugging Face model '{self.model_name}'. "
                f"Install transformers/torch and use a T4-compatible model. Error: {exc}"
            ) from exc

    def generate(self, prompt: str) -> str:
        if self.pipeline is None:
            raise RuntimeError("Local HF backend is not initialized.")

        gen_cfg = getattr(self.pipeline.model, "generation_config", None)
        if gen_cfg is not None:
            gen_cfg.max_length = None
            gen_cfg.max_new_tokens = 192

        output = self.pipeline(
            prompt,
            do_sample=True,
            temperature=0.7,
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
