import os
from dataclasses import dataclass


@dataclass
class ModelConfig:
    model_name: str = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct")
    backend: str = "local_hf"
    max_new_tokens: int = 192
    temperature: float = 0.7
    top_p: float = 0.95
    do_sample: bool = True
    trust_remote_code: bool = True


@dataclass
class ExperimentConfig:
    episodes: int = 1
    rounds_per_episode: int = 5
    demo_mode: bool = True
    log_dir: str = "logs"
    model: ModelConfig = None

    def __post_init__(self):
        if self.model is None:
            self.model = ModelConfig()
