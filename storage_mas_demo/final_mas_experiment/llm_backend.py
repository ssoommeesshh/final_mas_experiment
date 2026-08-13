class LocalHFBackend:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.pipeline = None
        self.generation_config = None
        self._load_model()

    def _load_model(self):
        try:
            from transformers import GenerationConfig, pipeline
            import torch
            self.pipeline = pipeline(
                "text-generation",
                model=self.model_name,
                device_map="auto",
                dtype=torch.float16,
                trust_remote_code=True,
            )
            if hasattr(self.pipeline, "model") and hasattr(self.pipeline.model, "generation_config"):
                gen_cfg = GenerationConfig.from_model_config(self.pipeline.model.config)
                gen_cfg.max_length = None
                gen_cfg.max_new_tokens = 256
                gen_cfg.do_sample = True
                gen_cfg.temperature = 0.7
                gen_cfg.top_p = 0.95
                gen_cfg.pad_token_id = self.pipeline.tokenizer.eos_token_id
                self.generation_config = gen_cfg
                self.pipeline.model.generation_config = gen_cfg
                if hasattr(self.pipeline.model, "config"):
                    self.pipeline.model.config.max_length = None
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
            generation_config=self.generation_config,
            return_full_text=True,
            clean_up_tokenization_spaces=False,
        )
        text = output[0]["generated_text"]
        return text[len(prompt):].strip()


class BackendFactory:
    @staticmethod
    def make(model_name: str):
        return LocalHFBackend(model_name=model_name)
